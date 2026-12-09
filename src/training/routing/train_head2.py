"""Frozen-backbone training and held-out evaluation script for Head 2 (5D Complexity Routing)."""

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
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from models import MMBertBackbone, RouterHead, SecurityHead  # noqa: E402
from models._config import load_config, resolve_dtype  # noqa: E402
from preprocessor import PreTokenizerNormalizer  # noqa: E402
from training.dataset import (  # noqa: E402
    ROUTING_DIMENSIONS,
    RoutingCollator,
    RoutingDataset,
    load_routing_splits,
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


def discover_checkpoints(ckpt_dir: Path) -> list[Path]:
    if not ckpt_dir.exists():
        return []
    return sorted(ckpt_dir.rglob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)


def select_head1_checkpoint(
    ckpt_dir: Path,
    selector: str | None = None,
    timeout: float = 15.0,
) -> Path:
    """Resolve a specific Head 1 checkpoint by path, filename, index, or interactive prompt."""
    available = discover_checkpoints(ckpt_dir)

    if selector is not None:
        sel = selector.strip()
        if sel.isdigit() and int(sel) < len(available):
            return available[int(sel)]
        in_dir = ckpt_dir / sel
        if in_dir.exists():
            return in_dir
        direct = resolve_repo_path(sel)
        if direct.exists():
            return direct
        raise FileNotFoundError(
            f"Could not find Head 1 checkpoint {selector!r} in {ckpt_dir}"
        )

    if not available:
        raise FileNotFoundError(f"No Head 1 .pt checkpoints found in {ckpt_dir}")

    print(f"\nAvailable Head 1 checkpoints in {ckpt_dir}:")
    for idx, p in enumerate(available):
        size_mb = p.stat().st_size / (1024**2)
        print(f"  [{idx}] {p.name} ({size_mb:.1f} MB)")

    if len(available) == 1 or not sys.stdin.isatty():
        print(f"[*] Selecting Head 1 checkpoint [0]: {available[0].name}")
        return available[0]

    print(
        f"Select Head 1 checkpoint index [0-{len(available) - 1}] (Enter/timeout -> 0): ",
        end="",
        flush=True,
    )
    ready, _, _ = select.select([sys.stdin], [], [], timeout)
    if not ready:
        print(f" [timeout -> 0: {available[0].name}]")
        return available[0]

    choice = sys.stdin.readline().strip()
    if not choice:
        return available[0]
    if choice.isdigit() and 0 <= int(choice) < len(available):
        return available[int(choice)]
    candidate = ckpt_dir / choice
    if candidate.exists():
        return candidate
    raise ValueError(f"Invalid checkpoint selection: {choice!r}")


def load_frozen_head1_stack(
    ckpt_path: Path,
    device: torch.device,
    amp_dtype: torch.dtype,
    config_path: Path,
) -> tuple[MMBertBackbone, SecurityHead, dict[str, Any]]:
    """Load Head 1 checkpoint into MMBertBackbone + SecurityHead and freeze all loaded weights."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)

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

    security_head = SecurityHead(dtype=target_dtype, config_path=config_path)
    head_key = (
        "security_head_state_dict"
        if "security_head_state_dict" in ckpt
        else "injection_head_state_dict"
    )
    sec_state = {
        k: v.to(dtype=target_dtype) if v.is_floating_point() else v
        for k, v in ckpt[head_key].items()
    }
    security_head.load_state_dict(sec_state)
    security_head.to(device).eval()
    for param in security_head.parameters():
        param.requires_grad = False

    head1_meta = {
        "head1_checkpoint": ckpt_path.name,
        "head1_phase": ckpt.get("phase"),
        "head1_epoch": ckpt.get("epoch"),
        "head1_val_metrics": ckpt.get("val_metrics"),
        "threshold": ckpt.get("threshold", 0.5),
        "calibrated_val_metrics": ckpt.get("calibrated_val_metrics"),
    }
    print(
        f"[*] Loaded frozen Head 1 stack from {ckpt_path.name} (threshold={head1_meta['threshold']})"
    )
    return backbone, security_head, head1_meta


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
    state_dict: dict[str, torch.Tensor], save_dtype: torch.dtype | None
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        t = v.detach().cpu()
        if save_dtype is not None and t.is_floating_point():
            t = t.to(dtype=save_dtype)
        out[k] = t
    return out


def _safe_corr(fn, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2 or np.std(y_true) < 1e-8 or np.std(y_pred) < 1e-8:
        return 0.0
    val = fn(y_true, y_pred).statistic
    return float(val) if np.isfinite(val) else 0.0


def compute_routing_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    sources: list[str],
    dimensions: tuple[str, ...],
) -> dict[str, Any]:
    diff = preds - targets
    overall_mae = float(np.mean(np.abs(diff)))
    overall_rmse = float(np.sqrt(np.mean(diff**2)))

    per_dim: dict[str, dict[str, float]] = {}
    pearsons: list[float] = []
    spearmans: list[float] = []
    for i, dim in enumerate(dimensions):
        y_t = targets[:, i]
        y_p = preds[:, i]
        r = _safe_corr(pearsonr, y_t, y_p)
        rho = _safe_corr(spearmanr, y_t, y_p)
        pearsons.append(r)
        spearmans.append(rho)
        per_dim[dim] = {
            "mae": float(np.mean(np.abs(y_p - y_t))),
            "rmse": float(np.sqrt(np.mean((y_p - y_t) ** 2))),
            "pearson": r,
            "spearman": rho,
            "pred_mean": float(np.mean(y_p)),
            "pred_std": float(np.std(y_p)),
            "true_std": float(np.std(y_t)),
        }

    src_df = pd.DataFrame({"source": sources, "abs_err": np.mean(np.abs(diff), axis=1)})
    per_source = {
        str(src): {"count": int(len(g)), "mae": float(g["abs_err"].mean())}
        for src, g in src_df.groupby("source")
    }

    return {
        "count": int(len(targets)),
        "mae": overall_mae,
        "rmse": overall_rmse,
        "mean_pearson": float(np.mean(pearsons)),
        "mean_spearman": float(np.mean(spearmans)),
        "per_dimension": per_dim,
        "per_source": per_source,
    }


def print_routing_metrics(title: str, metrics: dict[str, Any]) -> None:
    print(f"\n--- {title} ---")
    print(
        f"Overall | n={metrics['count']:,} | loss={metrics['loss']:.4f} | "
        f"MAE={metrics['mae']:.4f} | RMSE={metrics['rmse']:.4f} | "
        f"Pearson={metrics['mean_pearson']:.4f} | Spearman={metrics['mean_spearman']:.4f}"
    )
    print("Dimensions:")
    for dim, d_m in metrics["per_dimension"].items():
        print(
            f"  {dim:<22} | MAE={d_m['mae']:.4f} | RMSE={d_m['rmse']:.4f} | "
            f"r={d_m['pearson']:.4f} | rho={d_m['spearman']:.4f} | "
            f"pred_std={d_m['pred_std']:.3f} (true={d_m['true_std']:.3f})"
        )
    if metrics.get("per_source"):
        print("Top Sources by Count (MAE):")
        sorted_srcs = sorted(
            metrics["per_source"].items(), key=lambda x: -x[1]["count"]
        )[:12]
        for src, s_m in sorted_srcs:
            print(f"  {src:<28} | n={s_m['count']:<5} | MAE={s_m['mae']:.4f}")


def train_one_epoch(
    backbone: MMBertBackbone,
    router_head: RouterHead,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    criterion: nn.BCEWithLogitsLoss,
    device: torch.device,
    amp_dtype: torch.dtype,
    grad_accum_steps: int,
    max_grad_norm: float,
    epoch_label: str,
) -> float:
    backbone.eval()
    router_head.train()
    amp_enabled = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)

    total_loss = 0.0
    num_batches = 0
    optimizer.zero_grad(set_to_none=True)

    progress = tqdm(loader, desc=epoch_label, leave=False)
    for step, batch in enumerate(progress, start=1):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        targets = batch["target_route"].to(device, non_blocking=True)

        with (
            torch.no_grad(),
            torch.amp.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
            ),
        ):
            cls_emb = backbone(input_ids, attention_mask)["cls_embedding"]

        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
        ):
            logits = router_head(cls_emb.detach())
            loss = criterion(logits.float(), targets.float())

        (loss / grad_accum_steps).backward()
        total_loss += float(loss.item())
        num_batches += 1

        if (step % grad_accum_steps == 0) or (step == len(loader)):
            torch.nn.utils.clip_grad_norm_(router_head.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        progress.set_postfix(loss=f"{total_loss / num_batches:.4f}")

    return total_loss / max(1, num_batches)


@torch.inference_mode()
def evaluate(
    backbone: MMBertBackbone,
    router_head: RouterHead,
    loader: DataLoader,
    criterion: nn.BCEWithLogitsLoss,
    device: torch.device,
    amp_dtype: torch.dtype,
    dimensions: tuple[str, ...],
) -> dict[str, Any]:
    backbone.eval()
    router_head.eval()
    amp_enabled = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)

    total_loss = 0.0
    num_batches = 0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_sources: list[str] = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        targets = batch["target_route"].to(device, non_blocking=True)

        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
        ):
            cls_emb = backbone(input_ids, attention_mask)["cls_embedding"]
            logits = router_head(cls_emb)
            loss = criterion(logits.float(), targets.float())

        total_loss += float(loss.item())
        num_batches += 1
        preds = torch.sigmoid(logits.float()).cpu().numpy()
        all_preds.append(preds)
        all_targets.append(targets.cpu().numpy())
        all_sources.extend(batch["sources"])

    pred_arr = np.concatenate(all_preds, axis=0)
    target_arr = np.concatenate(all_targets, axis=0)
    metrics = compute_routing_metrics(pred_arr, target_arr, all_sources, dimensions)
    metrics["loss"] = total_loss / max(1, num_batches)
    return metrics


def save_unified_checkpoint(
    path: Path,
    backbone: MMBertBackbone,
    security_head: SecurityHead,
    router_head: RouterHead,
    head1_meta: dict[str, Any],
    epoch: int,
    val_metrics: dict[str, Any],
    full_cfg: dict[str, Any],
    session_id: str,
    timestamp: str,
    save_dtype: torch.dtype | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "backbone_state_dict": _cast_state_dict(backbone.state_dict(), save_dtype),
            "security_head_state_dict": _cast_state_dict(
                security_head.state_dict(), save_dtype
            ),
            "router_head_state_dict": _cast_state_dict(
                router_head.state_dict(), save_dtype
            ),
            "routing_dimensions": list(router_head.dimensions),
            "epoch": epoch,
            "val_metrics": val_metrics,
            "config": full_cfg,
            "session_id": session_id,
            "timestamp": timestamp,
            "checkpoint_dtype": str(save_dtype)
            if save_dtype is not None
            else "float32",
            **head1_meta,
        },
        path,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Head 2 (5D Complexity Routing) on frozen Head 1 backbone."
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
        help="Head 1 checkpoint index, filename inside head1_checkpoint_dir, or file path",
    )
    parser.add_argument(
        "--list-checkpoints",
        action="store_true",
        help="List Head 1 checkpoints and exit",
    )
    parser.add_argument(
        "--epochs", type=int, default=None, help="Override routing_training.epochs"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override routing_training.batch_size",
    )
    parser.add_argument(
        "--lr", type=float, default=None, help="Override routing_training.lr"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    full_cfg = load_config(args.config)
    model_cfg = full_cfg["model"]
    rt_cfg = full_cfg["routing_training"]
    data_cfg = full_cfg["data"]

    if args.epochs is not None:
        rt_cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        rt_cfg["batch_size"] = args.batch_size
    if args.lr is not None:
        rt_cfg["lr"] = args.lr

    head1_ckpt_dir = resolve_repo_path(rt_cfg["head1_checkpoint_dir"])
    if args.list_checkpoints:
        ckpts = discover_checkpoints(head1_ckpt_dir)
        print(f"Found {len(ckpts)} checkpoint(s) in {head1_ckpt_dir}:")
        for i, p in enumerate(ckpts):
            print(f"  [{i}] {p.name} ({p.stat().st_size / (1024**2):.1f} MB)")
        return

    set_seed(int(rt_cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = resolve_dtype(model_cfg["dtype"]) or torch.bfloat16
    save_dtype = resolve_dtype(rt_cfg.get("checkpoint_dtype", "bfloat16"))
    print(
        f"[*] Device: {device}"
        + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
    )

    selector = (
        args.checkpoint
        if args.checkpoint is not None
        else rt_cfg.get("head1_checkpoint")
    )
    head1_ckpt_path = select_head1_checkpoint(head1_ckpt_dir, selector=selector)
    backbone, security_head, head1_meta = load_frozen_head1_stack(
        ckpt_path=head1_ckpt_path,
        device=device,
        amp_dtype=amp_dtype,
        config_path=args.config,
    )

    dimensions = tuple(model_cfg["heads"].get("routing_dimensions", ROUTING_DIMENSIONS))
    train_path = resolve_repo_path(data_cfg["routing_train_path"])
    test_path = resolve_repo_path(data_cfg["routing_test_path"])
    train_df, val_df, test_df = load_routing_splits(
        train_path=train_path,
        test_path=test_path,
        val_split=float(rt_cfg["val_split"]),
        seed=int(rt_cfg["seed"]),
        dimensions=dimensions,
    )
    print(
        f"[*] Routing splits: train={len(train_df):,}, val={len(val_df):,}, test={len(test_df):,}"
    )

    normalizer = PreTokenizerNormalizer() if rt_cfg["normalize_prompts"] else None
    wrap_user_role = bool(rt_cfg["wrap_user_role"])
    tokenizer = AutoTokenizer.from_pretrained(model_cfg["name"])
    collator = RoutingCollator(
        tokenizer=tokenizer, max_length=int(rt_cfg["max_length"])
    )

    train_ds = RoutingDataset(
        train_df,
        dimensions=dimensions,
        normalizer=normalizer,
        wrap_user_role=wrap_user_role,
    )
    val_ds = RoutingDataset(
        val_df,
        dimensions=dimensions,
        normalizer=normalizer,
        wrap_user_role=wrap_user_role,
    )
    test_ds = RoutingDataset(
        test_df,
        dimensions=dimensions,
        normalizer=normalizer,
        wrap_user_role=wrap_user_role,
    )

    batch_size = int(rt_cfg["batch_size"])
    num_workers = int(rt_cfg["num_workers"])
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

    # Train RouterHead with float32 master weights on frozen backbone features
    router_head = RouterHead(dtype=torch.float32, config_path=args.config).to(device)
    criterion = nn.BCEWithLogitsLoss()

    epochs = int(rt_cfg["epochs"])
    grad_accum = int(rt_cfg["grad_accum_steps"])
    optimizer = torch.optim.AdamW(
        router_head.parameters(),
        lr=float(rt_cfg["lr"]),
        weight_decay=float(rt_cfg["weight_decay"]),
    )
    updates_per_epoch = max(1, (len(train_loader) + grad_accum - 1) // grad_accum)
    total_steps = max(1, updates_per_epoch * epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * float(rt_cfg["warmup_ratio"])),
        num_training_steps=total_steps,
    )

    session_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_short = str(model_cfg["name"]).split("/")[-1]
    session_id = f"head2_routing_{model_short}_{session_ts}_bs{batch_size * grad_accum}_e{epochs}"
    out_dir = resolve_repo_path(rt_cfg["checkpoint_dir"])
    prompt_timeout = float(rt_cfg.get("checkpoint_prompt_timeout", 5.0))

    best_score = (
        -1.0,
        float("inf"),
    )  # (mean_pearson, -val_mae) -> prefer lowest val_mae
    best_val_mae = float("inf")
    best_ckpt_path: Path | None = None
    best_auto_ckpt_path: Path | None = None

    print(
        f"\n[*] Training Head 2 (RouterHead, frozen backbone) for {epochs} epochs -> {out_dir}"
    )
    for epoch in range(1, epochs + 1):
        tr_loss = train_one_epoch(
            backbone=backbone,
            router_head=router_head,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=criterion,
            device=device,
            amp_dtype=amp_dtype,
            grad_accum_steps=grad_accum,
            max_grad_norm=float(rt_cfg["max_grad_norm"]),
            epoch_label=f"Epoch {epoch}/{epochs}",
        )

        if len(val_ds) > 0:
            val_m = evaluate(
                backbone,
                router_head,
                val_loader,
                criterion,
                device,
                amp_dtype,
                dimensions,
            )
            print(
                f"Epoch {epoch}/{epochs} | train_loss={tr_loss:.4f} | val_loss={val_m['loss']:.4f} | "
                f"val_MAE={val_m['mae']:.4f} | val_Pearson={val_m['mean_pearson']:.4f} | "
                f"val_Spearman={val_m['mean_spearman']:.4f}"
            )
            is_better = val_m["mae"] < best_val_mae
            choice = prompt_save_decision(
                f"    Save Head 2 checkpoint for epoch {epoch} (MAE={val_m['mae']:.4f}, r={val_m['mean_pearson']:.4f})? [y/n, enter=auto] ",
                timeout=prompt_timeout,
            )
            should_save = (choice == "y") or (choice == "auto" and is_better)
            if should_save:
                manual = choice == "y"
                suffix = "_manual.pt" if manual else ".pt"
                new_path = out_dir / (
                    f"{session_id}_e{epoch}_mae-{val_m['mae']:.4f}_r-{val_m['mean_pearson']:.4f}{suffix}"
                )
                save_unified_checkpoint(
                    path=new_path,
                    backbone=backbone,
                    security_head=security_head,
                    router_head=router_head,
                    head1_meta=head1_meta,
                    epoch=epoch,
                    val_metrics=val_m,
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
                    best_val_mae = val_m["mae"]
                    best_score = (val_m["mean_pearson"], val_m["mae"])
                best_ckpt_path = new_path
                print(f"    [*] Saved checkpoint -> {new_path.name}")
        else:
            print(f"Epoch {epoch}/{epochs} | train_loss={tr_loss:.4f}")

    if best_ckpt_path is not None and best_ckpt_path.exists():
        ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=True)
        router_head.load_state_dict(ckpt["router_head_state_dict"])
        if save_dtype is not None:
            router_head.to(dtype=save_dtype)
        print(
            f"\n[*] Loaded best Head 2 checkpoint: {best_ckpt_path.name} (best val_MAE={best_val_mae:.4f}, r={best_score[0]:.4f})"
        )

    test_metrics = evaluate(
        backbone, router_head, test_loader, criterion, device, amp_dtype, dimensions
    )
    print_routing_metrics(
        "HELD-OUT ROUTING TEST EVALUATION (test.parquet)", test_metrics
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"{session_id}_test_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "session_id": session_id,
                "timestamp": session_ts,
                "checkpoint": best_ckpt_path.name if best_ckpt_path else None,
                "head1_source": head1_meta,
                "test_metrics": test_metrics,
            },
            f,
            indent=2,
        )
    print(f"\n[*] Saved routing test report -> {report_path}")


if __name__ == "__main__":
    main()
