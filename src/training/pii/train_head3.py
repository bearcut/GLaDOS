"""Frozen-backbone training and held-out evaluation script for Head 3 (PII & Secrets NER)."""

from __future__ import annotations

import argparse
import json
import os
import random
import select
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from seqeval.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from seqeval.scheme import IOB2
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from models import (  # noqa: E402
    MMBertBackbone,
    PII_ENTITY_TYPES,
    TokenConvNERHead,
    io_tags_to_bio,
)
from models._config import load_config, resolve_dtype  # noqa: E402
from training.dataset import (  # noqa: E402
    PIICollator,
    PIIDataset,
    compute_pii_class_weights,
    load_pii_splits,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_repo_path(path_str: str | Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (REPO_ROOT / p)


def discover_head2_checkpoints(ckpt_dir: Path) -> list[Path]:
    """List candidate Head 2 routing .pt checkpoints inside the routing folder (newest first)."""
    if not ckpt_dir.exists():
        return []
    return sorted(ckpt_dir.rglob("*.pt"), key=lambda x: x.stat().st_mtime, reverse=True)


def _display_ckpt_label(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path)


def _is_within_dir(path: Path, parent_dir: Path) -> bool:
    try:
        path.resolve().relative_to(parent_dir.resolve())
        return True
    except ValueError:
        return False


def select_head2_checkpoint(
    ckpt_dir: Path,
    selector: str | None = None,
    timeout: float = 15.0,
) -> Path:
    """Resolve a Head 2 routing checkpoint strictly inside `ckpt_dir` by index, filename, or interactive prompt."""
    available = discover_head2_checkpoints(ckpt_dir)

    if selector is not None:
        sel = selector.strip()
        if sel.isdigit() and int(sel) < len(available):
            return available[int(sel)]
        candidate = ckpt_dir / sel
        if candidate.exists():
            return candidate
        direct = resolve_repo_path(sel)
        if direct.exists():
            if not _is_within_dir(direct, ckpt_dir):
                raise ValueError(
                    f"Head 3 training can only load checkpoints from routing folder {ckpt_dir}; got {direct}"
                )
            return direct
        raise FileNotFoundError(
            f"Could not find Head 2 checkpoint {selector!r} in {ckpt_dir}"
        )

    if not available:
        raise FileNotFoundError(f"No Head 2 .pt checkpoints found in {ckpt_dir}")

    print(f"\nAvailable Head 2 routing checkpoints in {ckpt_dir}:")
    for idx, p in enumerate(available):
        size_mb = p.stat().st_size / (1024**2)
        print(f"  [{idx}] {_display_ckpt_label(p)} ({size_mb:.1f} MB)")

    if len(available) == 1 or not sys.stdin.isatty():
        print(
            f"[*] Selecting Head 2 checkpoint [0]: {_display_ckpt_label(available[0])}"
        )
        return available[0]

    print(
        f"Select Head 2 checkpoint index [0-{len(available) - 1}] (Enter/timeout -> 0): ",
        end="",
        flush=True,
    )
    ready, _, _ = select.select([sys.stdin], [], [], timeout)
    if not ready:
        print(f" [timeout -> 0: {_display_ckpt_label(available[0])}]")
        return available[0]

    choice = sys.stdin.readline().strip()
    if not choice:
        return available[0]
    if choice.isdigit() and 0 <= int(choice) < len(available):
        return available[int(choice)]
    candidate = ckpt_dir / choice
    if candidate.exists():
        return candidate
    raise ValueError(
        f"Invalid checkpoint selection: {choice!r} (must be from {ckpt_dir})"
    )


def load_frozen_base_stack(
    ckpt_path: Path,
    device: torch.device,
    amp_dtype: torch.dtype,
    config_path: Path,
) -> tuple[MMBertBackbone, dict[str, Any], dict[str, Any]]:
    """
    Load MMBertBackbone weights from a Head 2 routing checkpoint, freeze the entire
    backbone, and preserve existing Head 1 + Head 2 state dicts/metadata.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if "backbone_state_dict" not in ckpt:
        raise KeyError(
            f"Checkpoint {ckpt_path} does not contain 'backbone_state_dict'."
        )
    if "router_head_state_dict" not in ckpt:
        raise ValueError(
            f"Checkpoint {ckpt_path} is not a Head 2 routing checkpoint (missing 'router_head_state_dict')."
        )

    backbone = MMBertBackbone(dtype=amp_dtype, config_path=config_path)
    target_dtype = backbone.backbone.dtype
    backbone_state = {
        k: v.to(dtype=target_dtype) if v.is_floating_point() else v
        for k, v in ckpt["backbone_state_dict"].items()
    }
    backbone.load_state_dict(backbone_state)
    backbone.to(device).eval()
    for param in backbone.parameters():
        param.requires_grad = False

    preserved_state: dict[str, Any] = {}
    if "security_head_state_dict" in ckpt:
        preserved_state["security_head_state_dict"] = ckpt["security_head_state_dict"]
    elif "injection_head_state_dict" in ckpt:
        preserved_state["security_head_state_dict"] = ckpt["injection_head_state_dict"]

    has_router = "router_head_state_dict" in ckpt
    if has_router:
        preserved_state["router_head_state_dict"] = ckpt["router_head_state_dict"]
        if "routing_dimensions" in ckpt:
            preserved_state["routing_dimensions"] = ckpt["routing_dimensions"]

    base_meta: dict[str, Any] = {
        "base_checkpoint": ckpt_path.name,
        "base_checkpoint_path": _display_ckpt_label(ckpt_path),
        "base_checkpoint_type": "head2_routing" if has_router else "head1_security",
        "head1_checkpoint": ckpt.get(
            "head1_checkpoint", ckpt_path.name if not has_router else None
        ),
        "head1_phase": ckpt.get("head1_phase", ckpt.get("phase")),
        "head1_epoch": ckpt.get(
            "head1_epoch", ckpt.get("epoch") if not has_router else None
        ),
        "threshold": ckpt.get("threshold", 0.5),
    }
    if "calibrated_val_metrics" in ckpt:
        base_meta["calibrated_val_metrics"] = ckpt["calibrated_val_metrics"]
    if has_router:
        base_meta["head2_checkpoint"] = ckpt_path.name
        base_meta["head2_epoch"] = ckpt.get("epoch")
        base_meta["head2_val_metrics"] = ckpt.get("val_metrics")
    else:
        base_meta["head1_val_metrics"] = ckpt.get("val_metrics")

    print(
        f"[*] Loaded frozen backbone ({base_meta['base_checkpoint_type']}) from {ckpt_path.name}"
    )
    return backbone, preserved_state, base_meta


def prompt_save_decision(prompt: str, timeout: float = 5.0) -> str:
    if timeout <= 0 or not sys.stdin.isatty():
        return "auto"
    print(prompt, end="", flush=True)
    ready, _, _ = select.select([sys.stdin], [], [], timeout)
    if not ready:
        print(" [timeout -> auto]")
        return "auto"
    ans = sys.stdin.readline().strip().lower()
    if ans in {"y", "yes"}:
        return "y"
    if ans in {"n", "no"}:
        return "n"
    return "auto"


def _cast_state_dict(
    state_dict: dict[str, torch.Tensor],
    save_dtype: torch.dtype | None,
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        t = v.detach().cpu()
        if save_dtype is not None and t.is_floating_point():
            t = t.to(dtype=save_dtype)
        out[k] = t
    return out


def compute_pii_metrics(
    true_tag_seqs: list[list[str]],
    pred_tag_seqs: list[list[str]],
    sources: list[str],
    clean_flags: list[bool],
    entity_types: tuple[str, ...],
) -> dict[str, Any]:
    """Compute strict entity-level seqeval F1/P/R and clean-negative row FPR."""
    if not true_tag_seqs:
        return {
            "count": 0,
            "precision": 0.0,
            "recall": 0.0,
            "micro_f1": 0.0,
            "macro_f1": 0.0,
            "weighted_f1": 0.0,
            "clean_negative_count": 0,
            "clean_negative_fp_count": 0,
            "clean_negative_fpr": 0.0,
            "clean_negative_fpr_pct": 0.0,
            "per_entity": {},
            "per_source": {},
        }

    report = classification_report(
        true_tag_seqs,
        pred_tag_seqs,
        mode="strict",
        scheme=IOB2,
        output_dict=True,
        zero_division=0,
    )
    micro_p = float(
        precision_score(
            true_tag_seqs,
            pred_tag_seqs,
            average="micro",
            mode="strict",
            scheme=IOB2,
            zero_division=0,
        )
    )
    micro_r = float(
        recall_score(
            true_tag_seqs,
            pred_tag_seqs,
            average="micro",
            mode="strict",
            scheme=IOB2,
            zero_division=0,
        )
    )
    micro_f1 = float(
        f1_score(
            true_tag_seqs,
            pred_tag_seqs,
            average="micro",
            mode="strict",
            scheme=IOB2,
            zero_division=0,
        )
    )
    macro_f1 = float(
        f1_score(
            true_tag_seqs,
            pred_tag_seqs,
            average="macro",
            mode="strict",
            scheme=IOB2,
            zero_division=0,
        )
    )
    weighted_f1 = float(report.get("weighted avg", {}).get("f1-score", 0.0))

    per_entity: dict[str, dict[str, float | int]] = {}
    for ent in entity_types:
        row = report.get(ent, {})
        per_entity[ent] = {
            "precision": float(row.get("precision", 0.0)),
            "recall": float(row.get("recall", 0.0)),
            "f1": float(row.get("f1-score", 0.0)),
            "support": int(row.get("support", 0)),
        }

    clean_total = 0
    clean_fp = 0
    by_source_idx: dict[str, list[int]] = {}
    for idx, (src, is_clean, pred_seq) in enumerate(
        zip(sources, clean_flags, pred_tag_seqs)
    ):
        by_source_idx.setdefault(src, []).append(idx)
        if is_clean:
            clean_total += 1
            if any(tag != "O" for tag in pred_seq):
                clean_fp += 1

    clean_fpr = float(clean_fp / clean_total) if clean_total > 0 else 0.0

    per_source: dict[str, dict[str, float | int]] = {}
    for src, idxs in sorted(by_source_idx.items()):
        s_true = [true_tag_seqs[i] for i in idxs]
        s_pred = [pred_tag_seqs[i] for i in idxs]
        s_clean_tot = sum(1 for i in idxs if clean_flags[i])
        s_clean_fp = sum(
            1
            for i in idxs
            if clean_flags[i] and any(t != "O" for t in pred_tag_seqs[i])
        )
        per_source[src] = {
            "count": int(len(idxs)),
            "micro_f1": float(
                f1_score(
                    s_true,
                    s_pred,
                    average="micro",
                    mode="strict",
                    scheme=IOB2,
                    zero_division=0,
                )
            ),
            "macro_f1": float(
                f1_score(
                    s_true,
                    s_pred,
                    average="macro",
                    mode="strict",
                    scheme=IOB2,
                    zero_division=0,
                )
            ),
            "clean_negative_count": int(s_clean_tot),
            "clean_negative_fpr": float(s_clean_fp / s_clean_tot)
            if s_clean_tot > 0
            else 0.0,
        }

    return {
        "count": int(len(true_tag_seqs)),
        "precision": micro_p,
        "recall": micro_r,
        "micro_f1": micro_f1,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "clean_negative_count": int(clean_total),
        "clean_negative_fp_count": int(clean_fp),
        "clean_negative_fpr": clean_fpr,
        "clean_negative_fpr_pct": clean_fpr * 100.0,
        "per_entity": per_entity,
        "per_source": per_source,
    }


def print_pii_metrics(title: str, metrics: dict[str, Any]) -> None:
    print(f"\n--- {title} ---")
    print(
        f"Overall | n={metrics['count']:,} | loss={metrics['loss']:.4f} | "
        f"Micro-F1={metrics['micro_f1']:.4f} | Macro-F1={metrics['macro_f1']:.4f} | "
        f"P={metrics['precision']:.4f} | R={metrics['recall']:.4f} | "
        f"CleanNeg-FPR={metrics['clean_negative_fpr']:.4f} "
        f"({metrics['clean_negative_fpr_pct']:.2f}%, "
        f"{metrics['clean_negative_fp_count']}/{metrics['clean_negative_count']})"
    )
    print("Per-Entity Strict BIO Metrics:")
    print(f"  {'Entity':<16} {'Prec':>8} {'Rec':>8} {'F1':>8} {'Support':>9}")
    for ent, e_m in metrics["per_entity"].items():
        print(
            f"  {ent:<16} {e_m['precision']:>8.4f} {e_m['recall']:>8.4f} "
            f"{e_m['f1']:>8.4f} {e_m['support']:>9,}"
        )
    if metrics.get("per_source"):
        print("Per-Source Breakdown:")
        for src, s_m in sorted(
            metrics["per_source"].items(), key=lambda x: -x[1]["count"]
        ):
            print(
                f"  {src:<26} | n={s_m['count']:<5} | Micro-F1={s_m['micro_f1']:.4f} | "
                f"Macro-F1={s_m['macro_f1']:.4f} | NegFPR={s_m['clean_negative_fpr']:.4f}"
            )


def _extract_ner_inputs(
    backbone_out: dict[str, Any],
    num_mix_layers: int,
    detach: bool = False,
) -> tuple[torch.Tensor, ...] | torch.Tensor:
    if num_mix_layers > 1:
        layers = backbone_out["hidden_states"][-num_mix_layers:]
        return tuple(h.detach() for h in layers) if detach else layers
    last = backbone_out["last_hidden_state"]
    return last.detach() if detach else last


def _format_scalar_mix(pii_head: TokenConvNERHead) -> str:
    if pii_head.scalar_mix is None:
        return "single-layer (last_hidden_state)"
    weights = pii_head.scalar_mix.get_normalized_weights()
    gamma = float(pii_head.scalar_mix.gamma.detach().float().item())
    k = len(weights)
    w_str = ", ".join(f"L{idx - k}:{w:.3f}" for idx, w in enumerate(weights))
    return f"gamma={gamma:.3f} [{w_str}]"


def train_one_epoch(
    backbone: MMBertBackbone,
    pii_head: TokenConvNERHead,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
    amp_dtype: torch.dtype,
    grad_accum_steps: int,
    max_grad_norm: float,
    num_classes: int,
    epoch_label: str,
) -> float:
    backbone.eval()
    pii_head.train()
    amp_enabled = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)
    num_mix_layers = pii_head.num_mix_layers
    use_hidden_mix = num_mix_layers > 1

    total_loss = 0.0
    num_batches = 0
    optimizer.zero_grad(set_to_none=True)

    progress = tqdm(loader, desc=epoch_label, leave=False)
    for step, batch in enumerate(progress, start=1):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        with (
            torch.no_grad(),
            torch.amp.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
            ),
        ):
            backbone_out = backbone(
                input_ids,
                attention_mask,
                output_hidden_states=use_hidden_mix,
            )
            ner_inputs = _extract_ner_inputs(backbone_out, num_mix_layers, detach=True)

        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
        ):
            logits = pii_head(ner_inputs, attention_mask=attention_mask)
            loss = criterion(logits.float().view(-1, num_classes), labels.view(-1))

        (loss / grad_accum_steps).backward()
        total_loss += float(loss.item())
        num_batches += 1

        if (step % grad_accum_steps == 0) or (step == len(loader)):
            torch.nn.utils.clip_grad_norm_(pii_head.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        progress.set_postfix(loss=f"{total_loss / num_batches:.4f}")

    return total_loss / max(1, num_batches)


@torch.inference_mode()
def evaluate(
    backbone: MMBertBackbone,
    pii_head: TokenConvNERHead,
    loader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
    amp_dtype: torch.dtype,
    id2label: dict[int, str],
    entity_types: tuple[str, ...],
) -> dict[str, Any]:
    backbone.eval()
    pii_head.eval()
    amp_enabled = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)
    num_classes = len(id2label)
    num_mix_layers = pii_head.num_mix_layers
    use_hidden_mix = num_mix_layers > 1

    total_loss = 0.0
    num_batches = 0
    true_tag_seqs: list[list[str]] = []
    pred_tag_seqs: list[list[str]] = []
    all_sources: list[str] = []
    all_clean_flags: list[bool] = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
        ):
            backbone_out = backbone(
                input_ids,
                attention_mask,
                output_hidden_states=use_hidden_mix,
            )
            ner_inputs = _extract_ner_inputs(backbone_out, num_mix_layers, detach=False)
            logits = pii_head(ner_inputs, attention_mask=attention_mask)
            loss = criterion(logits.float().view(-1, num_classes), labels.view(-1))

        total_loss += float(loss.item())
        num_batches += 1

        preds_np = logits.argmax(dim=-1).cpu().numpy()
        labels_np = labels.cpu().numpy()

        for row_true, row_pred in zip(labels_np, preds_np):
            active_mask = row_true != -100
            raw_true = [id2label[int(t)] for t in row_true[active_mask]]
            raw_pred = [id2label[int(p)] for p in row_pred[active_mask]]
            if pii_head.tagging_scheme == "io":
                true_tag_seqs.append(io_tags_to_bio(raw_true))
                pred_tag_seqs.append(io_tags_to_bio(raw_pred))
            else:
                true_tag_seqs.append(raw_true)
                pred_tag_seqs.append(raw_pred)

        all_sources.extend(batch["sources"])
        all_clean_flags.extend(batch["is_clean_negatives"])

    metrics = compute_pii_metrics(
        true_tag_seqs=true_tag_seqs,
        pred_tag_seqs=pred_tag_seqs,
        sources=all_sources,
        clean_flags=all_clean_flags,
        entity_types=entity_types,
    )
    metrics["loss"] = total_loss / max(1, num_batches)
    return metrics


def save_unified_checkpoint(
    path: Path,
    backbone: MMBertBackbone,
    pii_head: TokenConvNERHead,
    preserved_state: dict[str, Any],
    base_meta: dict[str, Any],
    epoch: int,
    eval_metrics: dict[str, Any],
    class_weights: list[float],
    full_cfg: dict[str, Any],
    session_id: str,
    timestamp: str,
    save_dtype: torch.dtype | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "backbone_state_dict": _cast_state_dict(backbone.state_dict(), save_dtype),
        "pii_head_state_dict": _cast_state_dict(pii_head.state_dict(), save_dtype),
        "pii_entities": list(pii_head.entity_types),
        "pii_tagging_scheme": pii_head.tagging_scheme,
        "pii_labels": list(pii_head.labels),
        "pii_bio_labels": list(pii_head.labels),
        "pii_scalar_mix_layers": int(pii_head.num_mix_layers),
        "pii_class_weights": class_weights,
        "epoch": epoch,
        "val_metrics": eval_metrics,
        "config": full_cfg,
        "session_id": session_id,
        "timestamp": timestamp,
        "checkpoint_dtype": str(save_dtype) if save_dtype is not None else "float32",
        **base_meta,
    }
    for key in ("security_head_state_dict", "router_head_state_dict"):
        if key in preserved_state:
            payload[key] = _cast_state_dict(preserved_state[key], save_dtype)
    if "routing_dimensions" in preserved_state:
        payload["routing_dimensions"] = preserved_state["routing_dimensions"]
    torch.save(payload, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Head 3 (PII & Secrets NER) on frozen Head 2 routing backbone."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "config.yaml",
        help="Path to configs/config.yaml",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Head 2 routing checkpoint index or filename inside head2_checkpoint_dir",
    )
    parser.add_argument(
        "--list-checkpoints",
        action="store_true",
        help="List available Head 2 routing checkpoints and exit",
    )
    parser.add_argument(
        "--epochs", type=int, default=None, help="Override pii_training.epochs"
    )
    parser.add_argument(
        "--batch-size", type=int, default=None, help="Override pii_training.batch_size"
    )
    parser.add_argument(
        "--lr", type=float, default=None, help="Override pii_training.lr"
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=None,
        help="Override pii_training.val_split (0 uses test split for selection)",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=None,
        help="Override output checkpoint/report directory",
    )
    parser.add_argument(
        "--save-name",
        type=str,
        default=None,
        help="Override final best checkpoint filename (e.g. custom_head3.pt)",
    )
    parser.add_argument(
        "--no-prompt",
        action="store_true",
        help="Disable per-epoch manual save prompt override",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    full_cfg = load_config(args.config)
    model_cfg = full_cfg["model"]
    pii_cfg = full_cfg["pii_training"]
    data_cfg = full_cfg["data"]

    if args.epochs is not None:
        pii_cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        pii_cfg["batch_size"] = args.batch_size
    if args.lr is not None:
        pii_cfg["lr"] = args.lr
    if args.val_split is not None:
        pii_cfg["val_split"] = args.val_split

    head2_ckpt_dir = resolve_repo_path(pii_cfg["head2_checkpoint_dir"])

    if args.list_checkpoints:
        ckpts = discover_head2_checkpoints(head2_ckpt_dir)
        print(f"Found {len(ckpts)} Head 2 routing checkpoint(s) in {head2_ckpt_dir}:")
        for i, p in enumerate(ckpts):
            print(
                f"  [{i}] {_display_ckpt_label(p)} ({p.stat().st_size / (1024**2):.1f} MB)"
            )
        return

    set_seed(int(pii_cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = resolve_dtype(model_cfg["dtype"]) or torch.bfloat16
    save_dtype = resolve_dtype(pii_cfg.get("checkpoint_dtype", "bfloat16"))
    print(
        f"[*] Device: {device}"
        + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
    )

    selector = (
        args.checkpoint
        if args.checkpoint is not None
        else pii_cfg.get("head2_checkpoint")
    )
    base_ckpt_path = select_head2_checkpoint(head2_ckpt_dir, selector=selector)
    backbone, preserved_state, base_meta = load_frozen_base_stack(
        ckpt_path=base_ckpt_path,
        device=device,
        amp_dtype=amp_dtype,
        config_path=args.config,
    )

    entity_types = tuple(model_cfg["heads"].get("pii_entities", PII_ENTITY_TYPES))
    train_path = resolve_repo_path(data_cfg["pii_train_path"])
    test_path = resolve_repo_path(data_cfg["pii_test_path"])
    train_df, val_df, test_df = load_pii_splits(
        train_path=train_path,
        test_path=test_path,
        val_split=float(pii_cfg["val_split"]),
        seed=int(pii_cfg["seed"]),
    )
    print(
        f"[*] PII splits: train={len(train_df):,}, val={len(val_df):,}, test={len(test_df):,}"
    )

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["name"], use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id or 0
    max_length = int(pii_cfg["max_length"])
    wrap_user_role = bool(pii_cfg["wrap_user_role"])
    role_prefix = str(pii_cfg.get("role_prefix", "[USER] "))

    t_tok0 = time.perf_counter()
    pii_head = TokenConvNERHead(dtype=torch.float32, config_path=args.config).to(device)
    label2id = pii_head.label2id
    id2label = pii_head.id2label
    num_classes = pii_head.num_classes
    scheme = pii_head.tagging_scheme

    train_ds = PIIDataset(
        train_df,
        tokenizer=tokenizer,
        max_length=max_length,
        wrap_user_role=wrap_user_role,
        role_prefix=role_prefix,
        entity_types=entity_types,
        label2id=label2id,
        scheme=scheme,
    )
    val_ds = PIIDataset(
        val_df,
        tokenizer=tokenizer,
        max_length=max_length,
        wrap_user_role=wrap_user_role,
        role_prefix=role_prefix,
        entity_types=entity_types,
        label2id=label2id,
        scheme=scheme,
    )
    test_ds = PIIDataset(
        test_df,
        tokenizer=tokenizer,
        max_length=max_length,
        wrap_user_role=wrap_user_role,
        role_prefix=role_prefix,
        entity_types=entity_types,
        label2id=label2id,
        scheme=scheme,
    )
    print(
        f"[*] Tokenized & {scheme.upper()}-aligned datasets in {time.perf_counter() - t_tok0:.2f}s (prefix={role_prefix!r})"
    )

    class_weights, token_counts = compute_pii_class_weights(
        train_ds,
        num_classes=num_classes,
        bio_labels=pii_head.labels,
        o_weight=float(pii_cfg.get("o_class_weight", 0.5)),
        min_entity_weight=float(pii_cfg.get("min_entity_weight", 1.0)),
        max_entity_weight=float(pii_cfg.get("max_entity_weight", 3.0)),
    )
    print(
        f"\n[*] Training Per-Label Token Counts & Dampened Sqrt Class Weights ({scheme.upper()}, {num_classes} classes):"
    )
    print(
        f"  [ 0] O                tokens={token_counts[0]:>9,} | weight={float(class_weights[0]):.4f}"
    )
    for ent in entity_types:
        i_id = label2id[f"I-{ent}"]
        b_id = label2id.get(f"B-{ent}")
        if b_id is not None:
            tot_tok = token_counts[b_id] + token_counts[i_id]
            print(
                f"  [{b_id:>2},{i_id:>2}] {ent:<12} tokens={tot_tok:>9,} "
                f"(B={token_counts[b_id]:>6,}, I={token_counts[i_id]:>7,}) | weight={float(class_weights[i_id]):.4f}"
            )
        else:
            print(
                f"  [{i_id:>2}] {f'I-{ent}':<14} tokens={token_counts[i_id]:>9,} | weight={float(class_weights[i_id]):.4f}"
            )

    collator = PIICollator(pad_token_id=tokenizer.pad_token_id)
    batch_size = int(pii_cfg["batch_size"])
    grad_accum = int(pii_cfg["grad_accum_steps"])
    num_workers = int(pii_cfg["num_workers"])
    pin_mem = device.type == "cuda"

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
        collate_fn=collator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
        collate_fn=collator,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
        collate_fn=collator,
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device=device, dtype=torch.float32),
        ignore_index=-100,
    )

    epochs = int(pii_cfg["epochs"])
    optimizer = torch.optim.AdamW(
        pii_head.parameters(),
        lr=float(pii_cfg["lr"]),
        weight_decay=float(pii_cfg["weight_decay"]),
    )
    updates_per_epoch = max(1, (len(train_loader) + grad_accum - 1) // grad_accum)
    total_steps = max(1, updates_per_epoch * epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * float(pii_cfg["warmup_ratio"])),
        num_training_steps=total_steps,
    )

    session_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_short = str(model_cfg["name"]).split("/")[-1]
    eff_bs = batch_size * grad_accum
    session_id = f"head3_pii_{model_short}_{session_ts}_bs{eff_bs}_e{epochs}"
    out_dir = resolve_repo_path(
        args.save_dir if args.save_dir is not None else pii_cfg["checkpoint_dir"]
    )
    prompt_timeout = (
        0.0 if args.no_prompt else float(pii_cfg.get("checkpoint_prompt_timeout", 5.0))
    )

    eval_loader = val_loader if len(val_ds) > 0 else test_loader
    eval_split_name = "val" if len(val_ds) > 0 else "test"

    best_score = (
        -1.0,
        -float("inf"),
        -1.0,
    )  # (macro_f1, -clean_negative_fpr, micro_f1)
    best_macro_f1 = -1.0
    best_ckpt_path: Path | None = None
    best_auto_ckpt_path: Path | None = None

    print(
        f"\n[*] Training Head 3 (TokenConvNERHead, frozen backbone) for {epochs} epochs -> {out_dir}"
    )
    for epoch in range(1, epochs + 1):
        tr_loss = train_one_epoch(
            backbone=backbone,
            pii_head=pii_head,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=criterion,
            device=device,
            amp_dtype=amp_dtype,
            grad_accum_steps=grad_accum,
            max_grad_norm=float(pii_cfg["max_grad_norm"]),
            num_classes=num_classes,
            epoch_label=f"Epoch {epoch}/{epochs}",
        )

        val_m = evaluate(
            backbone=backbone,
            pii_head=pii_head,
            loader=eval_loader,
            criterion=criterion,
            device=device,
            amp_dtype=amp_dtype,
            id2label=id2label,
            entity_types=entity_types,
        )
        print(
            f"Epoch {epoch}/{epochs} | train_loss={tr_loss:.4f} | {eval_split_name}_loss={val_m['loss']:.4f} | "
            f"{eval_split_name}_MacroF1={val_m['macro_f1']:.4f} | {eval_split_name}_MicroF1={val_m['micro_f1']:.4f} | "
            f"{eval_split_name}_CleanNegFPR={val_m['clean_negative_fpr']:.4f} ({val_m['clean_negative_fpr_pct']:.2f}%)"
        )
        print(f"    ScalarMix    : {_format_scalar_mix(pii_head)}")

        cur_score = (val_m["macro_f1"], -val_m["clean_negative_fpr"], val_m["micro_f1"])
        is_better = cur_score > best_score
        choice = prompt_save_decision(
            f"    Save Head 3 checkpoint for epoch {epoch} (MacroF1={val_m['macro_f1']:.4f}, MicroF1={val_m['micro_f1']:.4f}, NegFPR={val_m['clean_negative_fpr']:.4f})? [y/n, enter=auto] ",
            timeout=prompt_timeout,
        )
        should_save = (choice == "y") or (choice == "auto" and is_better)
        if should_save:
            manual = choice == "y"
            if args.save_name is not None:
                base_name = (
                    args.save_name[:-3]
                    if args.save_name.endswith(".pt")
                    else args.save_name
                )
                filename = f"{base_name}_manual.pt" if manual else f"{base_name}.pt"
            else:
                suffix = "_manual.pt" if manual else ".pt"
                filename = (
                    f"{session_id}_e{epoch}_mf1-{val_m['macro_f1']:.4f}_"
                    f"f1-{val_m['micro_f1']:.4f}_nfpr-{val_m['clean_negative_fpr']:.4f}{suffix}"
                )
            new_path = out_dir / filename
            save_unified_checkpoint(
                path=new_path,
                backbone=backbone,
                pii_head=pii_head,
                preserved_state=preserved_state,
                base_meta=base_meta,
                epoch=epoch,
                eval_metrics=val_m,
                class_weights=[float(w) for w in class_weights.tolist()],
                full_cfg=full_cfg,
                session_id=session_id,
                timestamp=session_ts,
                save_dtype=save_dtype,
            )
            if not manual:
                if (
                    best_auto_ckpt_path is not None
                    and best_auto_ckpt_path != new_path
                    and best_auto_ckpt_path.exists()
                ):
                    best_auto_ckpt_path.unlink()
                best_auto_ckpt_path = new_path
            if is_better or best_ckpt_path is None:
                best_score = cur_score
                best_macro_f1 = val_m["macro_f1"]
            best_ckpt_path = new_path
            print(f"    [*] Saved checkpoint -> {new_path.name}")

    if best_ckpt_path is not None and best_ckpt_path.exists():
        ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=True)
        pii_head.load_state_dict(ckpt["pii_head_state_dict"])
        if save_dtype is not None:
            pii_head.to(dtype=save_dtype)
        print(
            f"\n[*] Loaded best Head 3 checkpoint: {best_ckpt_path.name} "
            f"(best {eval_split_name}_MacroF1={best_macro_f1:.4f})"
        )

    test_metrics = evaluate(
        backbone=backbone,
        pii_head=pii_head,
        loader=test_loader,
        criterion=criterion,
        device=device,
        amp_dtype=amp_dtype,
        id2label=id2label,
        entity_types=entity_types,
    )
    print_pii_metrics("HELD-OUT PII NER TEST EVALUATION (test.parquet)", test_metrics)
    print(f"\n[*] Best Checkpoint ScalarMix: {_format_scalar_mix(pii_head)}")

    scalar_mix_info = None
    if pii_head.scalar_mix is not None:
        scalar_mix_info = {
            "num_layers": int(pii_head.num_mix_layers),
            "gamma": float(pii_head.scalar_mix.gamma.detach().float().item()),
            "weights": pii_head.scalar_mix.get_normalized_weights(),
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"{session_id}_test_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "session_id": session_id,
                "timestamp": session_ts,
                "checkpoint": best_ckpt_path.name if best_ckpt_path else None,
                "base_source": base_meta,
                "pii_entities": list(entity_types),
                "pii_tagging_scheme": scheme,
                "pii_labels": list(pii_head.labels),
                "scalar_mix": scalar_mix_info,
                "class_weights": {
                    lbl: float(w)
                    for lbl, w in zip(pii_head.labels, class_weights.tolist())
                },
                "test_metrics": test_metrics,
            },
            f,
            indent=2,
        )
    print(f"\n[*] Saved PII NER test report -> {report_path}")


if __name__ == "__main__":
    main()
