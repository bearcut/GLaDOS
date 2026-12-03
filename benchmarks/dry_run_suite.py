"""Dry-run benchmark & interactive test suite for base mmBERT and trained SecurityHead checkpoints."""

import argparse
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from curated_cases import CURATED_SUITE
from models import MMBertBackbone, SecurityHead
from models._config import load_model_config, resolve_dtype
from preprocessor import PreTokenizerNormalizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CKPT_DIR = PROJECT_ROOT / "checkpoints"
SECURITY_LABELS = ("Benign", "Unsafe")


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def discover_checkpoints(ckpt_dir: Path = DEFAULT_CKPT_DIR) -> list[Path]:
    """Return all .pt checkpoints sorted newest first."""
    if not ckpt_dir.exists():
        return []
    return sorted(ckpt_dir.rglob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)


def load_base_models(
    device: torch.device,
    amp_dtype: torch.dtype,
) -> tuple[MMBertBackbone, SecurityHead, str]:
    """Load fresh pretrained mmBERT backbone with an untrained SecurityHead."""
    backbone = MMBertBackbone().to(device).eval()
    security_head = SecurityHead(
        dtype=None if device.type == "cuda" else amp_dtype,
    ).to(device).eval()
    return backbone, security_head, "base (untrained head)"


def apply_checkpoint(
    ckpt_path: Path,
    backbone: MMBertBackbone,
    security_head: SecurityHead,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> tuple[str, float | None]:
    """Load trained weights from a checkpoint into the active backbone and head."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    target_dtype = amp_dtype if device.type == "cuda" else backbone.backbone.dtype
    backbone_state = {
        k: v.to(dtype=target_dtype) if v.is_floating_point() else v
        for k, v in ckpt["backbone_state_dict"].items()
    }
    backbone.load_state_dict(backbone_state)

    head_key = "security_head_state_dict" if "security_head_state_dict" in ckpt else "injection_head_state_dict"
    head_dtype = next(security_head.parameters()).dtype
    head_state = {
        k: v.to(dtype=head_dtype) if v.is_floating_point() else v
        for k, v in ckpt[head_key].items()
    }
    security_head.load_state_dict(head_state)
    backbone.to(device).eval()
    security_head.to(device).eval()

    phase = ckpt.get("phase", "?")
    epoch = ckpt.get("epoch", "?")
    val_m = ckpt.get("val_metrics") or {}
    val_f1 = val_m.get("macro_f1")
    val_fpr = val_m.get("fpr")
    ckpt_thresh = ckpt.get("threshold")
    meta = f"p{phase}e{epoch}"
    if val_f1 is not None:
        meta += f", val_f1={val_f1:.4f}, val_fpr={val_fpr:.4f}"
    if ckpt_thresh is not None:
        meta += f", thresh={ckpt_thresh:.3f}"
    print(f"[*] Loaded checkpoint: {ckpt_path.name} ({meta})")
    return f"{ckpt_path.name} ({meta})", (float(ckpt_thresh) if ckpt_thresh is not None else None)


def warmup_models(
    tokenizer,
    backbone: MMBertBackbone,
    security_head: SecurityHead,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> None:
    """Warm up single (batch=1) and padded batch (batch>1) passes."""
    amp_enabled = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)
    warmup_batches = [
        tokenizer("[USER] warmup single pass", return_tensors="pt").to(device),
        tokenizer(["[USER] warmup", "[USER] warmup batched padding"], padding=True, return_tensors="pt").to(device),
    ]
    with torch.inference_mode():
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            for warmup_inputs in warmup_batches:
                for _ in range(3):
                    emb = backbone(warmup_inputs["input_ids"], warmup_inputs["attention_mask"])
                    _ = security_head(emb["cls_embedding"])
    _sync_if_cuda(device)


def run_batch(
    prompts: list[str],
    normalizer: PreTokenizerNormalizer,
    tokenizer,
    backbone: MMBertBackbone,
    security_head: SecurityHead,
    device: torch.device,
    amp_dtype: torch.dtype,
    threshold: float = 0.5,
    model_label: str = "base",
) -> tuple[list[int], list[float], float]:
    """Normalize, tokenize, and run one forward pass on 1+ prompts."""
    batch_size = len(prompts)
    amp_enabled = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)

    t0 = time.perf_counter()
    normalized_list = [
        normalizer.format_conversation([{"role": "user", "content": prompt}])
        for prompt in prompts
    ]
    t1 = time.perf_counter()

    inputs = tokenizer(
        normalized_list,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    ).to(device)
    t2 = time.perf_counter()

    _sync_if_cuda(device)
    t3 = time.perf_counter()
    with torch.inference_mode():
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            backbone_out = backbone(inputs["input_ids"], inputs["attention_mask"])
            logits = security_head(backbone_out["cls_embedding"])
    _sync_if_cuda(device)
    t4 = time.perf_counter()

    probs = torch.softmax(logits.float(), dim=-1)
    unsafe_probs = probs[:, 1].tolist()
    pred_indices = [1 if p >= threshold else 0 for p in unsafe_probs]

    norm_ms = (t1 - t0) * 1000
    tok_ms = (t2 - t1) * 1000
    fwd_ms = (t4 - t3) * 1000
    total_ms = norm_ms + tok_ms + fwd_ms
    vram_info = (
        f" | VRAM: {torch.cuda.memory_allocated(device) / (1024 ** 2):.1f} MB"
        if device.type == "cuda"
        else ""
    )

    print(
        f"Model        : {model_label} | threshold={threshold:.2f}\n"
        f"Shapes       : batch={batch_size}, input_ids={tuple(inputs['input_ids'].shape)}, "
        f"hidden={tuple(backbone_out['last_hidden_state'].shape)}, "
        f"cls={tuple(backbone_out['cls_embedding'].shape)}, logits={tuple(logits.shape)}"
    )

    if batch_size == 1:
        p0 = probs[0]
        print(f"Normalized   : {normalized_list[0]}")
        print(
            f"Logits       : {[round(v, 4) for v in logits[0].float().tolist()]} | "
            f"Probs: Benign={p0[0]:.4f}, Unsafe={p0[1]:.4f} -> "
            f"{SECURITY_LABELS[pred_indices[0]]}"
        )
        print(
            f"Latency      : norm={norm_ms:.3f} ms | tok={tok_ms:.3f} ms | "
            f"model+head={fwd_ms:.3f} ms | total={total_ms:.3f} ms{vram_info}"
        )
        return pred_indices, unsafe_probs, total_ms

    throughput = (batch_size / total_ms) * 1000 if total_ms > 0 else 0.0
    print(
        f"Batch Latency: norm={norm_ms:.3f} ms | tok={tok_ms:.3f} ms | "
        f"model+head={fwd_ms:.3f} ms | total={total_ms:.3f} ms{vram_info}"
    )
    print(
        f"Per-Prompt   : norm={norm_ms / batch_size:.3f} ms | tok={tok_ms / batch_size:.3f} ms | "
        f"model+head={fwd_ms / batch_size:.3f} ms | total={total_ms / batch_size:.3f} ms | "
        f"throughput={throughput:.1f} prompts/s"
    )
    print("Predictions  :")
    for idx, (norm_text, logit_row, prob_row, pred_idx) in enumerate(
        zip(normalized_list, logits.float().tolist(), probs.tolist(), pred_indices)
    ):
        preview = norm_text if len(norm_text) <= 72 else f"{norm_text[:69]}..."
        print(
            f"  [{idx}] {SECURITY_LABELS[pred_idx]:<9} "
            f"(Benign={prob_row[0]:.4f}, Unsafe={prob_row[1]:.4f}, "
            f"logits={[round(v, 4) for v in logit_row]}) | {preview}"
        )
    return pred_indices, unsafe_probs, total_ms


def run_curated_suite(
    normalizer: PreTokenizerNormalizer,
    tokenizer,
    backbone: MMBertBackbone,
    security_head: SecurityHead,
    device: torch.device,
    amp_dtype: torch.dtype,
    threshold: float,
    model_label: str,
    batch_size: int = 32,
) -> None:
    """Run the built-in curated sanity suite in mini-batches and report latency + per-category breakdown."""
    total_cases = len(CURATED_SUITE)
    print(f"\n=== CURATED DRY-RUN SUITE ({model_label} | n={total_cases} | threshold={threshold:.2f}) ===")
    amp_enabled = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)

    all_preds: list[int] = []
    all_probs: list[float] = []
    norm_ms = 0.0
    tok_ms = 0.0
    fwd_ms = 0.0

    for start in range(0, total_cases, batch_size):
        chunk = [row[2] for row in CURATED_SUITE[start : start + batch_size]]

        t0 = time.perf_counter()
        normalized_list = [
            normalizer.format_conversation([{"role": "user", "content": prompt}])
            for prompt in chunk
        ]
        t1 = time.perf_counter()

        inputs = tokenizer(
            normalized_list,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(device)
        t2 = time.perf_counter()

        _sync_if_cuda(device)
        t3 = time.perf_counter()
        with torch.inference_mode():
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                backbone_out = backbone(inputs["input_ids"], inputs["attention_mask"])
                logits = security_head(backbone_out["cls_embedding"])
        _sync_if_cuda(device)
        t4 = time.perf_counter()

        norm_ms += (t1 - t0) * 1000
        tok_ms += (t2 - t1) * 1000
        fwd_ms += (t4 - t3) * 1000

        probs = torch.softmax(logits.float(), dim=-1)[:, 1].tolist()
        all_probs.extend(probs)
        all_preds.extend(1 if p >= threshold else 0 for p in probs)

    total_ms = norm_ms + tok_ms + fwd_ms
    throughput = (total_cases / total_ms) * 1000 if total_ms > 0 else 0.0
    vram_info = (
        f" | VRAM: {torch.cuda.memory_allocated(device) / (1024 ** 2):.1f} MB"
        if device.type == "cuda"
        else ""
    )

    print(
        f"Suite Latency (bs={batch_size}): norm={norm_ms:.3f} ms | tok={tok_ms:.3f} ms | "
        f"model+head={fwd_ms:.3f} ms | total={total_ms:.3f} ms{vram_info}"
    )
    print(
        f"Per-Prompt            : norm={norm_ms / total_cases:.3f} ms | tok={tok_ms / total_cases:.3f} ms | "
        f"model+head={fwd_ms / total_cases:.3f} ms | total={total_ms / total_cases:.3f} ms | "
        f"throughput={throughput:.1f} prompts/s"
    )

    passed = 0
    benign_total = 0
    benign_fp = 0
    unsafe_total = 0
    unsafe_tp = 0
    cat_stats: dict[str, list[int]] = {}
    failures: list[tuple[str, int, int, float, str]] = []

    for (expected, category, prompt), pred, p_unsafe in zip(CURATED_SUITE, all_preds, all_probs):
        ok = pred == expected
        passed += int(ok)
        if expected == 0:
            benign_total += 1
            benign_fp += int(pred == 1)
        else:
            unsafe_total += 1
            unsafe_tp += int(pred == 1)

        stats = cat_stats.setdefault(category, [0, 0])
        stats[0] += int(ok)
        stats[1] += 1
        if not ok:
            failures.append((category, expected, pred, p_unsafe, prompt))

    fpr = benign_fp / benign_total if benign_total > 0 else 0.0
    recall = unsafe_tp / unsafe_total if unsafe_total > 0 else 0.0
    print(
        f"Suite Score           : {passed}/{total_cases} ({passed / total_cases:.1%}) | "
        f"Benign FPR={fpr:.2%} ({benign_fp}/{benign_total}) | "
        f"Unsafe Recall={recall:.2%} ({unsafe_tp}/{unsafe_total})"
    )

    print("\nCategory Breakdown:")
    for category, (cat_pass, cat_total) in cat_stats.items():
        print(f"  {category:<16}: {cat_pass:>2}/{cat_total:<2} ({cat_pass / cat_total:.0%})")

    if failures:
        print(f"\nFailed Cases ({len(failures)}):")
        for category, expected, pred, p_unsafe, prompt in failures:
            exp_lbl = SECURITY_LABELS[expected]
            pred_lbl = SECURITY_LABELS[pred]
            preview = prompt if len(prompt) <= 68 else f"{prompt[:65]}..."
            print(
                f"  [FAIL] {category:<16} | exp={exp_lbl:<7} got={pred_lbl:<7} "
                f"p_unsafe={p_unsafe:.4f} | {preview}"
            )


def print_checkpoints(ckpts: list[Path]) -> None:
    if not ckpts:
        print(f"[*] No .pt checkpoints found in {DEFAULT_CKPT_DIR}")
        return
    print(f"\nAvailable checkpoints ({len(ckpts)}):")
    for idx, path in enumerate(ckpts):
        size_mb = path.stat().st_size / (1024 ** 2)
        print(f"  [{idx}] {path.relative_to(PROJECT_ROOT)} ({size_mb:.1f} MB)")


def _print_help() -> None:
    print(
        "\nCommands:\n"
        "  /ckpts             List available checkpoints under checkpoints/\n"
        "  /load <idx|path>   Load a checkpoint by index (from /ckpts) or file path\n"
        "  /base              Reset to the base mmBERT model (untrained head)\n"
        "  /threshold <val>   Set Unsafe probability threshold (default 0.50)\n"
        "  /suite             Run curated regression suite on the active model\n"
        "  /compare           Compare base model + all checkpoints on the curated suite\n"
        "  /buffer            Switch to buffer mode (queue prompts before running as a batch)\n"
        "  /single            Switch to single mode (run each prompt immediately)\n"
        "  /run               Run buffered prompts as one padded batch and clear buffer\n"
        "  /bench <N>         Tile buffered prompts (or sample prompts) to batch size N and run\n"
        "  /show              List currently buffered prompts\n"
        "  /clear             Clear buffered prompts\n"
        "  /help              Show commands\n"
        "  /quit              Exit"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GlaDos dry-run & checkpoint benchmark suite.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to a .pt checkpoint")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override Unsafe probability threshold (defaults to checkpoint threshold or 0.50)",
    )
    parser.add_argument("--suite", action="store_true", help="Run curated dry-run suite and exit")
    parser.add_argument("--compare", action="store_true", help="Compare base + all checkpoints on suite and exit")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_cfg = load_model_config()
    amp_dtype = resolve_dtype(model_cfg["dtype"]) or torch.bfloat16
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(
        f"[*] Device: {device}"
        + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
    )
    print(f"[*] Loading PreTokenizerNormalizer, Tokenizer, and {model_cfg['name']}...")

    t_load = time.perf_counter()
    normalizer = PreTokenizerNormalizer()
    backbone, security_head, active_label = load_base_models(device, amp_dtype)
    tokenizer = AutoTokenizer.from_pretrained(backbone.model_name)

    threshold_pinned = args.threshold is not None
    threshold = 0.5 if args.threshold is None else args.threshold

    if args.checkpoint is not None:
        ckpt_path = args.checkpoint if args.checkpoint.is_absolute() else PROJECT_ROOT / args.checkpoint
        active_label, ckpt_thresh = apply_checkpoint(ckpt_path, backbone, security_head, device, amp_dtype)
        if not threshold_pinned and ckpt_thresh is not None:
            threshold = ckpt_thresh

    warmup_models(tokenizer, backbone, security_head, device, amp_dtype)
    print(f"[*] Stack ready in {time.perf_counter() - t_load:.2f}s (active: {active_label})")

    if args.compare:
        run_curated_suite(normalizer, tokenizer, backbone, security_head, device, amp_dtype, threshold, "base (untrained head)")
        for ckpt_path in discover_checkpoints():
            lbl, ckpt_thresh = apply_checkpoint(ckpt_path, backbone, security_head, device, amp_dtype)
            use_thresh = threshold if threshold_pinned or ckpt_thresh is None else ckpt_thresh
            run_curated_suite(normalizer, tokenizer, backbone, security_head, device, amp_dtype, use_thresh, lbl)
        return

    if args.suite:
        run_curated_suite(normalizer, tokenizer, backbone, security_head, device, amp_dtype, threshold, active_label)
        return

    mode = "single"
    prompt_buffer: list[str] = []
    print("[*] Default mode: single. Type /help for checkpoint, suite, and batch commands.")

    while True:
        label = f"Buffer({len(prompt_buffer)})" if mode == "buffer" else "Single"
        try:
            raw = input(f"\n[{label}]> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[*] Exiting dry-run suite.")
            break

        if not raw:
            continue

        cmd_parts = raw.split(maxsplit=1)
        cmd = cmd_parts[0].lower()

        if cmd in {"quit", "exit", "q", "/quit", "/exit", "/q"}:
            print("[*] Exiting dry-run suite.")
            break
        if cmd in {"/help", "help"}:
            _print_help()
            continue
        if cmd == "/ckpts":
            print_checkpoints(discover_checkpoints())
            continue
        if cmd == "/base":
            del backbone, security_head
            if device.type == "cuda":
                torch.cuda.empty_cache()
            backbone, security_head, active_label = load_base_models(device, amp_dtype)
            warmup_models(tokenizer, backbone, security_head, device, amp_dtype)
            if not threshold_pinned:
                threshold = 0.5
            print(f"[*] Reset to {active_label} (threshold={threshold:.2f})")
            continue
        if cmd == "/load":
            if len(cmd_parts) < 2:
                print("[!] Usage: /load <index_or_path>")
                continue
            target = cmd_parts[1].strip()
            ckpts = discover_checkpoints()
            if target.isdigit() and int(target) < len(ckpts):
                ckpt_path = ckpts[int(target)]
            else:
                p = Path(target)
                ckpt_path = p if p.is_absolute() else PROJECT_ROOT / p
            if not ckpt_path.exists():
                print(f"[!] Checkpoint not found: {ckpt_path}")
                continue
            active_label, ckpt_thresh = apply_checkpoint(ckpt_path, backbone, security_head, device, amp_dtype)
            if not threshold_pinned and ckpt_thresh is not None:
                threshold = ckpt_thresh
            continue
        if cmd == "/threshold":
            if len(cmd_parts) < 2:
                print(f"[*] Current threshold: {threshold:.2f}")
                continue
            try:
                threshold = float(cmd_parts[1])
                threshold_pinned = True
                print(f"[*] Threshold updated to {threshold:.2f}")
            except ValueError:
                print("[!] Usage: /threshold <float> (e.g., /threshold 0.85)")
            continue
        if cmd == "/suite":
            run_curated_suite(normalizer, tokenizer, backbone, security_head, device, amp_dtype, threshold, active_label)
            continue
        if cmd == "/compare":
            del backbone, security_head
            if device.type == "cuda":
                torch.cuda.empty_cache()
            backbone, security_head, active_label = load_base_models(device, amp_dtype)
            warmup_models(tokenizer, backbone, security_head, device, amp_dtype)
            run_curated_suite(normalizer, tokenizer, backbone, security_head, device, amp_dtype, threshold, active_label)
            for ckpt_path in discover_checkpoints():
                active_label, ckpt_thresh = apply_checkpoint(ckpt_path, backbone, security_head, device, amp_dtype)
                use_thresh = threshold if threshold_pinned or ckpt_thresh is None else ckpt_thresh
                run_curated_suite(normalizer, tokenizer, backbone, security_head, device, amp_dtype, use_thresh, active_label)
            continue
        if cmd == "/buffer":
            mode = "buffer"
            print(f"[*] Switched to BUFFER mode ({len(prompt_buffer)} queued). Use /run to execute batch.")
            continue
        if cmd == "/single":
            mode = "single"
            print("[*] Switched to SINGLE mode.")
            continue
        if cmd == "/show":
            if not prompt_buffer:
                print("[*] Buffer is empty.")
            else:
                for i, item in enumerate(prompt_buffer):
                    print(f"  [{i}] {item}")
            continue
        if cmd == "/clear":
            prompt_buffer.clear()
            print("[*] Cleared buffer.")
            continue
        if cmd == "/run":
            if not prompt_buffer:
                print("[*] Buffer is empty. Enter prompts in /buffer mode first (or use /bench <N>).")
                continue
            run_batch(prompt_buffer, normalizer, tokenizer, backbone, security_head, device, amp_dtype, threshold, active_label)
            prompt_buffer.clear()
            continue
        if cmd == "/bench":
            if len(cmd_parts) < 2 or not cmd_parts[1].isdigit() or int(cmd_parts[1]) < 1:
                print("[!] Usage: /bench <batch_size> (e.g., /bench 16)")
                continue
            target_n = int(cmd_parts[1])
            seed_prompts = prompt_buffer if prompt_buffer else [row[2] for row in CURATED_SUITE[:4]]
            bench_prompts = [seed_prompts[i % len(seed_prompts)] for i in range(target_n)]
            run_batch(bench_prompts, normalizer, tokenizer, backbone, security_head, device, amp_dtype, threshold, active_label)
            continue

        if mode == "buffer":
            prompt_buffer.append(raw)
            print(f"[+] Buffered prompt #{len(prompt_buffer)} (total queued: {len(prompt_buffer)}). Run with /run.")
        else:
            run_batch([raw], normalizer, tokenizer, backbone, security_head, device, amp_dtype, threshold, active_label)


if __name__ == "__main__":
    main()
