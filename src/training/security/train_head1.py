"""Two-phase training and held-out evaluation script for Head 1 (Security)."""

import argparse
import json
import os
import random
import select
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from models import MMBertBackbone, SecurityHead
from models._config import load_config, resolve_dtype
from preprocessor import PreTokenizerNormalizer
from training.dataset import (
    MultiTaskCollator,
    MultiTaskSecurityDataset,
    load_security_splits,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def set_seed(seed: int) -> None:
    """Fix RNG seeds for reproducible splits and head initialization."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer_and_scheduler(
    backbone: MMBertBackbone,
    security_head: SecurityHead,
    phase: int,
    num_epochs: int,
    steps_per_epoch: int,
    grad_accum_steps: int,
    train_cfg: dict,
):
    """Build AdamW optimizer and cosine LR scheduler for the active training phase."""
    weight_decay = float(train_cfg["weight_decay"])

    if phase == 1:
        param_groups = [
            {"params": security_head.parameters(), "lr": float(train_cfg["phase1_lr"])},
        ]
    else:
        backbone_trainable = [p for p in backbone.parameters() if p.requires_grad]
        param_groups = [
            {
                "params": backbone_trainable,
                "lr": float(train_cfg["phase2_backbone_lr"]),
            },
            {
                "params": security_head.parameters(),
                "lr": float(train_cfg["phase2_head_lr"]),
            },
        ]

    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)

    updates_per_epoch = max(
        1, (steps_per_epoch + grad_accum_steps - 1) // grad_accum_steps
    )
    total_steps = max(1, updates_per_epoch * num_epochs)
    warmup_steps = int(total_steps * float(train_cfg["warmup_ratio"]))

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    return optimizer, scheduler


def train_one_epoch(
    backbone: MMBertBackbone,
    security_head: SecurityHead,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
    amp_dtype: torch.dtype,
    grad_accum_steps: int,
    max_grad_norm: float,
    loss_weight: float,
    epoch_label: str,
) -> float:
    """Run one training epoch with BF16 autocast and gradient accumulation."""
    backbone.train()
    security_head.train()
    amp_enabled = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)

    total_loss = 0.0
    num_batches = 0
    optimizer.zero_grad(set_to_none=True)

    progress = tqdm(loader, desc=epoch_label, leave=False)
    for step, batch in enumerate(progress, start=1):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["label_sec"].to(device, non_blocking=True)

        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
        ):
            emb = backbone(input_ids, attention_mask)
            logits = security_head(emb["cls_embedding"])
            loss = loss_weight * criterion(logits, labels)

        scaled_loss = loss / grad_accum_steps
        scaled_loss.backward()

        total_loss += float(loss.item())
        num_batches += 1

        is_update_step = (step % grad_accum_steps == 0) or (step == len(loader))
        if is_update_step:
            trainable_params = [
                p
                for group in optimizer.param_groups
                for p in group["params"]
                if p.requires_grad
            ]
            torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        progress.set_postfix(loss=f"{total_loss / num_batches:.4f}")

    return total_loss / max(1, num_batches)


@torch.no_grad()
def evaluate(
    backbone: MMBertBackbone,
    security_head: SecurityHead,
    loader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
    amp_dtype: torch.dtype,
    threshold: float = 0.5,
    return_probs: bool = False,
) -> dict | tuple[dict, list[int], list[float]]:
    """Evaluate Head 1 and compute overall, per-bucket, and per-source metrics."""
    backbone.eval()
    security_head.eval()
    amp_enabled = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)

    total_loss = 0.0
    num_batches = 0
    all_probs: list[float] = []
    all_preds: list[int] = []
    all_labels: list[int] = []
    all_sources: list[str] = []
    all_buckets: list[str] = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["label_sec"].to(device, non_blocking=True)

        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
        ):
            emb = backbone(input_ids, attention_mask)
            logits = security_head(emb["cls_embedding"])
            loss = criterion(logits.float(), labels)

        total_loss += float(loss.item())
        num_batches += 1

        unsafe_probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist()
        preds = [1 if p >= threshold else 0 for p in unsafe_probs]
        all_probs.extend(unsafe_probs)
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().tolist())
        all_sources.extend(batch["sources"])
        all_buckets.extend(batch["buckets"])

    metrics = _compute_metrics(all_labels, all_preds)
    metrics["threshold"] = float(threshold)
    metrics["loss"] = total_loss / max(1, num_batches)

    eval_df = pd.DataFrame(
        {
            "label": all_labels,
            "pred": all_preds,
            "source": all_sources,
            "bucket": all_buckets,
        }
    )

    per_bucket: dict[str, dict[str, float]] = {}
    for bucket, group in eval_df.groupby("bucket"):
        per_bucket[str(bucket)] = _compute_metrics(
            group["label"].tolist(), group["pred"].tolist()
        )
    metrics["per_bucket"] = per_bucket

    per_source: dict[str, dict[str, float]] = {}
    for source, group in eval_df.groupby("source"):
        per_source[str(source)] = _compute_metrics(
            group["label"].tolist(), group["pred"].tolist()
        )
    metrics["per_source"] = per_source

    if return_probs:
        return metrics, all_labels, all_probs
    return metrics


def checkpoint_score(
    val_metrics: dict, target_max_fpr: float
) -> tuple[int, float, float]:
    """
    Rank checkpoints with an FPR constraint:
      1) Feasible (val_fpr <= target_max_fpr) beats infeasible.
      2) Among feasible checkpoints: maximize unsafe recall, then macro_f1.
      3) Before any epoch is feasible: minimize val_fpr, then maximize macro_f1.
    """
    fpr = val_metrics["fpr"]
    if fpr <= target_max_fpr:
        return (1, val_metrics["recall"], val_metrics["macro_f1"])
    return (0, -fpr, val_metrics["macro_f1"])


def calibrate_threshold(
    labels: list[int],
    probs: list[float],
    target_fpr: float = 0.005,
) -> tuple[float, dict[str, float]]:
    """
    Sweep operating thresholds on the validation split to find the lowest threshold
    satisfying val_fpr <= target_fpr (maximizing unsafe recall).
    """
    candidates = [round(i * 0.005, 3) for i in range(100, 200)]  # 0.500 .. 0.995
    feasible: list[tuple[float, dict[str, float]]] = []
    all_scored: list[tuple[float, dict[str, float]]] = []

    for thresh in candidates:
        preds = [1 if p >= thresh else 0 for p in probs]
        m = _compute_metrics(labels, preds)
        all_scored.append((thresh, m))
        if m["fpr"] <= target_fpr:
            feasible.append((thresh, m))

    if feasible:
        best_thresh, best_m = max(
            feasible,
            key=lambda item: (item[1]["recall"], item[1]["macro_f1"], -item[0]),
        )
        return best_thresh, best_m

    best_thresh, best_m = min(
        all_scored, key=lambda item: (item[1]["fpr"], -item[1]["recall"], item[0])
    )
    return best_thresh, best_m


def _compute_metrics(labels: list[int], preds: list[int]) -> dict[str, float]:
    acc = accuracy_score(labels, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        labels,
        preds,
        average="binary",
        pos_label=1,
        zero_division=0,
    )
    _, _, macro_f1, _ = precision_recall_fscore_support(
        labels,
        preds,
        average="macro",
        zero_division=0,
    )

    benign_total = sum(1 for y in labels if y == 0)
    false_positives = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 1)
    fpr = false_positives / benign_total if benign_total > 0 else 0.0

    return {
        "count": len(labels),
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "macro_f1": float(macro_f1),
        "fpr": float(fpr),
    }


def print_metrics_table(title: str, metrics: dict) -> None:
    """Print readable overall, per-bucket, and per-source evaluation metrics."""
    print(f"\n--- {title} ---")
    print(
        f"Overall | n={metrics['count']} | loss={metrics['loss']:.4f} | "
        f"acc={metrics['accuracy']:.4f} | macro_f1={metrics['macro_f1']:.4f} | "
        f"unsafe_p={metrics['precision']:.4f} | unsafe_r={metrics['recall']:.4f} | "
        f"unsafe_f1={metrics['f1']:.4f} | benign_fpr={metrics['fpr']:.4f}"
    )

    if metrics.get("per_bucket"):
        print("Buckets:")
        for bucket, b_m in sorted(metrics["per_bucket"].items()):
            print(
                f"  {bucket:<20} | n={b_m['count']:<5} | acc={b_m['accuracy']:.4f} | "
                f"unsafe_r={b_m['recall']:.4f} | benign_fpr={b_m['fpr']:.4f}"
            )

    print("Sources:")
    for source, src_m in sorted(metrics.get("per_source", {}).items()):
        print(
            f"  {source:<28} | n={src_m['count']:<5} | acc={src_m['accuracy']:.4f} | "
            f"macro_f1={src_m['macro_f1']:.4f} | unsafe_f1={src_m['f1']:.4f} | "
            f"benign_fpr={src_m['fpr']:.4f}"
        )


def build_session_id(model_cfg: dict, train_cfg: dict, timestamp: str) -> str:
    """Build a readable training session identifier for checkpoint/report filenames."""
    model_short = str(model_cfg["name"]).split("/")[-1]
    weights = "-".join(str(w) for w in train_cfg["security_class_weights"])
    ls = train_cfg["label_smoothing"]
    bs = int(train_cfg["batch_size"]) * int(train_cfg["grad_accum_steps"])
    p1 = int(train_cfg["phase1_epochs"])
    p2 = int(train_cfg["phase2_epochs"])
    return f"head1_security_{model_short}_{timestamp}_cw{weights}_ls{ls}_bs{bs}_p1e{p1}-p2e{p2}"


def build_checkpoint_path(
    ckpt_dir: Path,
    session_id: str,
    phase: int,
    epoch: int,
    val_metrics: dict,
    manual: bool = False,
) -> Path:
    """Format a checkpoint filename containing session details, epoch, and validation metrics."""
    suffix = "_manual.pt" if manual else ".pt"
    if val_metrics:
        f1 = val_metrics["macro_f1"]
        fpr = val_metrics["fpr"]
        return (
            ckpt_dir
            / f"{session_id}_p{phase}e{epoch}_f1-{f1:.4f}_fpr-{fpr:.4f}{suffix}"
        )
    return ckpt_dir / f"{session_id}_p{phase}e{epoch}{suffix}"


def prompt_checkpoint_decision(prompt: str, timeout: float = 5.0) -> str:
    """
    Ask whether to save an epoch checkpoint, timing out after `timeout` seconds.

    Returns:
      "y"    -> force-save this epoch
      "n"    -> skip saving this epoch
      "auto" -> timed out or empty/Enter -> follow automated criteria
    """
    if timeout <= 0 or not sys.stdin.isatty():
        return "auto"

    print(prompt, end="", flush=True)
    answer = ""

    if os.name == "nt":
        import msvcrt

        deadline = time.monotonic() + timeout
        chars: list[str] = []
        while time.monotonic() < deadline:
            if msvcrt.kbhit():
                ch = msvcrt.getwch()
                if ch in ("\r", "\n"):
                    print()
                    answer = "".join(chars)
                    break
                if ch == "\x08":
                    if chars:
                        chars.pop()
                        print("\b \b", end="", flush=True)
                else:
                    chars.append(ch)
                    print(ch, end="", flush=True)
            time.sleep(0.05)
        else:
            print(" [timeout -> auto]")
            return "auto"
    else:
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
        if not ready:
            print(" [timeout -> auto]")
            return "auto"
        answer = sys.stdin.readline()

    normalized = answer.strip().lower()
    if normalized in {"y", "yes"}:
        return "y"
    if normalized in {"n", "no"}:
        return "n"
    return "auto"


def _cast_state_dict(
    state_dict: dict[str, torch.Tensor],
    save_dtype: torch.dtype | None,
) -> dict[str, torch.Tensor]:
    """Move weights to CPU and cast floating-point tensors to save_dtype."""
    out: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        tensor = v.detach().cpu()
        if save_dtype is not None and tensor.is_floating_point():
            tensor = tensor.to(dtype=save_dtype)
        out[k] = tensor
    return out


def save_checkpoint(
    path: Path,
    backbone: MMBertBackbone,
    security_head: SecurityHead,
    phase: int,
    epoch: int,
    val_metrics: dict,
    config: dict,
    session_id: str,
    timestamp: str,
    save_dtype: torch.dtype | None = torch.bfloat16,
    threshold: float = 0.5,
) -> None:
    """Save backbone + Head 1 weights (in save_dtype) and session metadata to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "session_id": session_id,
            "timestamp": timestamp,
            "phase": phase,
            "epoch": epoch,
            "threshold": float(threshold),
            "checkpoint_dtype": str(save_dtype)
            if save_dtype is not None
            else "float32",
            "val_metrics": val_metrics,
            "config": config,
            "backbone_state_dict": _cast_state_dict(backbone.state_dict(), save_dtype),
            "security_head_state_dict": _cast_state_dict(
                security_head.state_dict(), save_dtype
            ),
        },
        path,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Head 1 (Text Security Detection)."
    )
    parser.add_argument(
        "--config", type=Path, default=None, help="Optional path to config.yaml"
    )
    parser.add_argument(
        "--batch-size", type=int, default=None, help="Override training batch size"
    )
    parser.add_argument(
        "--phase1-epochs", type=int, default=None, help="Override Phase 1 epochs"
    )
    parser.add_argument(
        "--phase2-epochs", type=int, default=None, help="Override Phase 2 epochs"
    )
    parser.add_argument(
        "--no-prompt",
        action="store_true",
        help="Disable the post-epoch manual checkpoint save prompt",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    full_cfg = load_config(args.config)
    model_cfg = full_cfg["model"]
    train_cfg = full_cfg["training"]

    if args.batch_size is not None:
        train_cfg["batch_size"] = args.batch_size
    if args.phase1_epochs is not None:
        train_cfg["phase1_epochs"] = args.phase1_epochs
    if args.phase2_epochs is not None:
        train_cfg["phase2_epochs"] = args.phase2_epochs

    set_seed(int(train_cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = resolve_dtype(model_cfg["dtype"]) or torch.bfloat16
    print(
        f"[*] Device: {device}"
        + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
    )

    # 1. Load stratified train/val splits and untouched held-out test set
    train_path = PROJECT_ROOT / train_cfg["train_parquet"]
    test_path = PROJECT_ROOT / train_cfg["test_parquet"]
    train_df, val_df, test_df = load_security_splits(
        train_path=train_path,
        test_path=test_path,
        val_split=float(train_cfg["val_split"]),
        seed=int(train_cfg["seed"]),
    )
    print(
        f"[*] Splits: train={len(train_df):,}, val={len(val_df):,}, test={len(test_df):,}"
    )

    # 2. Build datasets and dynamic-padding DataLoaders
    normalizer = PreTokenizerNormalizer() if train_cfg["normalize_prompts"] else None
    wrap_user_role = bool(train_cfg["wrap_user_role"])

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["name"])
    collator = MultiTaskCollator(
        tokenizer=tokenizer, max_length=int(train_cfg["max_length"])
    )

    train_ds = MultiTaskSecurityDataset(
        train_df, normalizer=normalizer, wrap_user_role=wrap_user_role
    )
    val_ds = MultiTaskSecurityDataset(
        val_df, normalizer=normalizer, wrap_user_role=wrap_user_role
    )
    test_ds = MultiTaskSecurityDataset(
        test_df, normalizer=normalizer, wrap_user_role=wrap_user_role
    )

    batch_size = int(train_cfg["batch_size"])
    num_workers = int(train_cfg["num_workers"])
    pin_memory = device.type == "cuda"

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collator,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collator,
    )

    # 3. Load backbone in float32 master weights so Phase 2 AdamW updates don't underflow,
    #    while forward/loss run under BF16 autocast.
    backbone = MMBertBackbone(dtype=torch.float32, config_path=args.config).to(device)
    security_head = SecurityHead(config_path=args.config).to(device)

    raw_class_weights = [float(w) for w in train_cfg["security_class_weights"]]
    expected_classes = int(model_cfg["heads"]["num_security_classes"])
    if len(raw_class_weights) != expected_classes:
        raise ValueError(
            f"Expected {expected_classes} security_class_weights, got {len(raw_class_weights)}"
        )

    class_weights = torch.tensor(raw_class_weights, dtype=torch.float32, device=device)
    label_smoothing = float(train_cfg["label_smoothing"])
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        ignore_index=-100,
        label_smoothing=label_smoothing,
    )
    print(
        f"[*] Loss: Asymmetric CrossEntropyLoss | "
        f"class_weights={raw_class_weights} | label_smoothing={label_smoothing}"
    )
    loss_weight = float(train_cfg["loss_weights"]["security"])
    grad_accum_steps = int(train_cfg["grad_accum_steps"])
    max_grad_norm = float(train_cfg["max_grad_norm"])

    target_max_val_fpr = float(train_cfg.get("target_max_val_fpr", 0.01))
    calibration_target_fpr = float(train_cfg.get("calibration_target_fpr", 0.005))
    save_dtype = resolve_dtype(train_cfg.get("checkpoint_dtype", "bfloat16"))
    prompt_timeout = (
        0.0
        if args.no_prompt
        else float(train_cfg.get("checkpoint_prompt_timeout", 5.0))
    )

    session_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_id = build_session_id(model_cfg, train_cfg, session_ts)
    ckpt_dir = PROJECT_ROOT / train_cfg["checkpoint_dir"]
    best_auto_ckpt_path: Path | None = None
    best_ckpt_path: Path | None = None
    best_score: tuple[int, float, float] | None = None
    print(
        f"[*] Training session: {session_id} | "
        f"ckpt_dtype={save_dtype} | target_max_val_fpr={target_max_val_fpr:.3f}"
    )

    # 4. Run Phase 1 (backbone frozen) -> Phase 2 (top-K layers unfrozen)
    phase_schedule = [
        (1, int(train_cfg["phase1_epochs"])),
        (2, int(train_cfg["phase2_epochs"])),
    ]

    for phase, num_epochs in phase_schedule:
        if num_epochs <= 0:
            continue

        backbone.set_training_phase(phase)
        trainable_count = sum(
            p.numel() for p in backbone.parameters() if p.requires_grad
        )
        head_count = sum(
            p.numel() for p in security_head.parameters() if p.requires_grad
        )
        print(
            f"\n=== Phase {phase} ({num_epochs} epochs) | "
            f"Backbone trainable params: {trainable_count:,} | Head params: {head_count:,} ==="
        )

        optimizer, scheduler = build_optimizer_and_scheduler(
            backbone=backbone,
            security_head=security_head,
            phase=phase,
            num_epochs=num_epochs,
            steps_per_epoch=len(train_loader),
            grad_accum_steps=grad_accum_steps,
            train_cfg=train_cfg,
        )

        for epoch in range(1, num_epochs + 1):
            train_loss = train_one_epoch(
                backbone=backbone,
                security_head=security_head,
                loader=train_loader,
                optimizer=optimizer,
                scheduler=scheduler,
                criterion=criterion,
                device=device,
                amp_dtype=amp_dtype,
                grad_accum_steps=grad_accum_steps,
                max_grad_norm=max_grad_norm,
                loss_weight=loss_weight,
                epoch_label=f"Phase {phase} Epoch {epoch}/{num_epochs}",
            )

            if len(val_ds) > 0:
                val_metrics = evaluate(
                    backbone=backbone,
                    security_head=security_head,
                    loader=val_loader,
                    criterion=criterion,
                    device=device,
                    amp_dtype=amp_dtype,
                )
                print(
                    f"Phase {phase} Epoch {epoch}/{num_epochs} | "
                    f"train_loss={train_loss:.4f} | val_loss={val_metrics['loss']:.4f} | "
                    f"val_acc={val_metrics['accuracy']:.4f} | val_unsafe_r={val_metrics['recall']:.4f} | "
                    f"val_macro_f1={val_metrics['macro_f1']:.4f} | val_benign_fpr={val_metrics['fpr']:.4f}"
                )

                score = checkpoint_score(val_metrics, target_max_val_fpr)
                auto_should_save = best_score is None or score > best_score
                criteria_hint = "AUTO: SAVE" if auto_should_save else "AUTO: SKIP"
                choice = prompt_checkpoint_decision(
                    f"    Save checkpoint? [y/n, Enter=auto ({criteria_hint}) | {prompt_timeout:g}s timeout]: ",
                    timeout=prompt_timeout,
                )

                if choice == "n":
                    print("    [*] Skipped checkpoint save (manual).")
                elif choice == "y" or (choice == "auto" and auto_should_save):
                    is_manual_override = choice == "y" and not auto_should_save
                    if auto_should_save:
                        best_score = score
                    new_ckpt_path = build_checkpoint_path(
                        ckpt_dir,
                        session_id,
                        phase,
                        epoch,
                        val_metrics,
                        manual=is_manual_override,
                    )
                    save_checkpoint(
                        path=new_ckpt_path,
                        backbone=backbone,
                        security_head=security_head,
                        phase=phase,
                        epoch=epoch,
                        val_metrics=val_metrics,
                        config=full_cfg,
                        session_id=session_id,
                        timestamp=session_ts,
                        save_dtype=save_dtype,
                    )
                    if not is_manual_override:
                        if (
                            best_auto_ckpt_path is not None
                            and best_auto_ckpt_path != new_ckpt_path
                            and best_auto_ckpt_path.exists()
                        ):
                            best_auto_ckpt_path.unlink()
                        best_auto_ckpt_path = new_ckpt_path
                    best_ckpt_path = new_ckpt_path
                    tag = (
                        "manual"
                        if is_manual_override
                        else ("feasible" if score[0] == 1 else "min-fpr")
                    )
                    print(
                        f"    [*] Saved checkpoint ({tag}) -> {best_ckpt_path.name} "
                        f"(fpr={val_metrics['fpr']:.4f}, recall={val_metrics['recall']:.4f}, "
                        f"macro_f1={val_metrics['macro_f1']:.4f})"
                    )
            else:
                print(
                    f"Phase {phase} Epoch {epoch}/{num_epochs} | train_loss={train_loss:.4f}"
                )
                choice = prompt_checkpoint_decision(
                    f"    Save checkpoint? [y/n, Enter=auto (AUTO: SAVE) | {prompt_timeout:g}s timeout]: ",
                    timeout=prompt_timeout,
                )
                if choice == "n":
                    print("    [*] Skipped checkpoint save (manual).")
                else:
                    new_ckpt_path = build_checkpoint_path(
                        ckpt_dir, session_id, phase, epoch, {}
                    )
                    save_checkpoint(
                        path=new_ckpt_path,
                        backbone=backbone,
                        security_head=security_head,
                        phase=phase,
                        epoch=epoch,
                        val_metrics={},
                        config=full_cfg,
                        session_id=session_id,
                        timestamp=session_ts,
                        save_dtype=save_dtype,
                    )
                    if (
                        best_auto_ckpt_path is not None
                        and best_auto_ckpt_path != new_ckpt_path
                        and best_auto_ckpt_path.exists()
                    ):
                        best_auto_ckpt_path.unlink()
                    best_auto_ckpt_path = new_ckpt_path
                    best_ckpt_path = new_ckpt_path
                    print(f"    [*] Saved checkpoint -> {best_ckpt_path.name}")

    # 5. Reload best checkpoint in deployment dtype, calibrate threshold on val, and evaluate on test
    if best_ckpt_path is not None and best_ckpt_path.exists():
        checkpoint = torch.load(best_ckpt_path, map_location=device, weights_only=True)
        backbone.load_state_dict(checkpoint["backbone_state_dict"])
        security_head.load_state_dict(checkpoint["security_head_state_dict"])
        if save_dtype is not None:
            backbone.to(dtype=save_dtype)
            security_head.to(dtype=save_dtype)
        val_f1 = checkpoint["val_metrics"].get("macro_f1")
        f1_msg = f", val_macro_f1={val_f1:.4f}" if val_f1 is not None else ""
        print(
            f"\n[*] Loaded best checkpoint: {best_ckpt_path.name} "
            f"(Phase {checkpoint['phase']} Epoch {checkpoint['epoch']}{f1_msg})"
        )

    calibrated_threshold = 0.5
    calibrated_val_metrics = None
    if len(val_ds) > 0:
        _, val_labels, val_probs = evaluate(
            backbone=backbone,
            security_head=security_head,
            loader=val_loader,
            criterion=criterion,
            device=device,
            amp_dtype=amp_dtype,
            return_probs=True,
        )
        calibrated_threshold, calibrated_val_metrics = calibrate_threshold(
            val_labels, val_probs, target_fpr=calibration_target_fpr
        )
        print(
            f"[*] Val threshold calibration (target FPR <= {calibration_target_fpr:.3f}): "
            f"threshold={calibrated_threshold:.3f} | val_fpr={calibrated_val_metrics['fpr']:.4f} | "
            f"val_recall={calibrated_val_metrics['recall']:.4f} | val_macro_f1={calibrated_val_metrics['macro_f1']:.4f}"
        )

        if best_ckpt_path is not None and best_ckpt_path.exists():
            checkpoint["threshold"] = calibrated_threshold
            checkpoint["calibrated_val_metrics"] = calibrated_val_metrics
            torch.save(checkpoint, best_ckpt_path)

    test_metrics_default = evaluate(
        backbone=backbone,
        security_head=security_head,
        loader=test_loader,
        criterion=criterion,
        device=device,
        amp_dtype=amp_dtype,
        threshold=0.5,
    )
    print_metrics_table(
        "HELD-OUT TEST EVALUATION (test.parquet @ threshold=0.50)", test_metrics_default
    )

    test_metrics_calibrated = test_metrics_default
    if calibrated_threshold != 0.5:
        test_metrics_calibrated = evaluate(
            backbone=backbone,
            security_head=security_head,
            loader=test_loader,
            criterion=criterion,
            device=device,
            amp_dtype=amp_dtype,
            threshold=calibrated_threshold,
        )
        print_metrics_table(
            f"HELD-OUT TEST EVALUATION (test.parquet @ calibrated threshold={calibrated_threshold:.3f})",
            test_metrics_calibrated,
        )

    report_path = ckpt_dir / f"{session_id}_test_report.json"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "session_id": session_id,
                "timestamp": session_ts,
                "checkpoint": best_ckpt_path.name if best_ckpt_path else None,
                "checkpoint_dtype": str(save_dtype)
                if save_dtype is not None
                else "float32",
                "calibrated_threshold": calibrated_threshold,
                "calibrated_val_metrics": calibrated_val_metrics,
                "test_at_0_50": test_metrics_default,
                **test_metrics_calibrated,
            },
            f,
            indent=2,
        )
    print(f"\n[*] Saved test evaluation report -> {report_path}")


if __name__ == "__main__":
    main()
