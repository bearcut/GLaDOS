"""Dry-run benchmark & interactive test suite for base mmBERT and trained SecurityHead checkpoints."""

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from curated_cases import CURATED_SUITE
from models import MMBertBackbone, RouterHead, SecurityHead
from models._config import load_model_config, resolve_dtype
from preprocessor import PreTokenizerNormalizer
from router import ModelRouter
DEFAULT_CKPT_DIR = PROJECT_ROOT / "checkpoints"
SECURITY_LABELS = ("Benign", "Unsafe")
ROUTING_DIMS = ("creativity_scope", "reasoning", "constraint_ct", "domain_knowledge", "contextual_knowledge")
ROUTING_SHORT = ("cre", "reas", "con", "dom", "ctx")
ROUTING_WEIGHTS = (0.25, 0.30, 0.15, 0.20, 0.10)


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
) -> tuple[MMBertBackbone, SecurityHead, RouterHead, str, bool]:
    """Load fresh pretrained mmBERT backbone with untrained SecurityHead and RouterHead."""
    backbone = MMBertBackbone().to(device).eval()
    head_dtype = None if device.type == "cuda" else amp_dtype
    security_head = SecurityHead(dtype=head_dtype).to(device).eval()
    router_head = RouterHead(dtype=head_dtype).to(device).eval()
    return backbone, security_head, router_head, "base (untrained heads)", False


def resolve_checkpoint_target(target: str, ckpts: list[Path]) -> Path:
    """Resolve checkpoint by list index, relative/absolute path, or filename under checkpoints/."""
    if target.isdigit() and int(target) < len(ckpts):
        return ckpts[int(target)]
    p = Path(target)
    if p.is_absolute() and p.exists():
        return p
    rel = PROJECT_ROOT / p
    if rel.exists():
        return rel
    for candidate in ckpts:
        if candidate.name == target:
            return candidate
    return rel


def apply_checkpoint(
    ckpt_path: Path,
    backbone: MMBertBackbone,
    security_head: SecurityHead,
    router_head: RouterHead,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> tuple[str, float | None, bool]:
    """Load trained weights from a Head 1 or unified Head 1+2 checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    target_dtype = amp_dtype if device.type == "cuda" else backbone.backbone.dtype
    backbone_state = {
        k: v.to(dtype=target_dtype) if v.is_floating_point() else v
        for k, v in ckpt["backbone_state_dict"].items()
    }
    backbone.load_state_dict(backbone_state)

    head_key = "security_head_state_dict" if "security_head_state_dict" in ckpt else "injection_head_state_dict"
    sec_dtype = next(security_head.parameters()).dtype
    sec_state = {
        k: v.to(dtype=sec_dtype) if v.is_floating_point() else v
        for k, v in ckpt[head_key].items()
    }
    security_head.load_state_dict(sec_state)

    has_router = "router_head_state_dict" in ckpt
    if has_router:
        rt_dtype = next(router_head.parameters()).dtype
        rt_state = {
            k: v.to(dtype=rt_dtype) if v.is_floating_point() else v
            for k, v in ckpt["router_head_state_dict"].items()
        }
        router_head.load_state_dict(rt_state)
    else:
        # Reset untrained router head weights when switching back to a Head 1-only checkpoint
        fresh_rt = RouterHead(dtype=next(router_head.parameters()).dtype)
        router_head.load_state_dict(fresh_rt.state_dict())

    backbone.to(device).eval()
    security_head.to(device).eval()
    router_head.to(device).eval()

    phase = ckpt.get("phase", ckpt.get("head1_phase", "?"))
    epoch = ckpt.get("epoch", "?")
    val_m = ckpt.get("val_metrics") or {}
    ckpt_thresh = ckpt.get("threshold")
    if has_router:
        mae = val_m.get("mae")
        pear = val_m.get("mean_pearson")
        meta = f"h2e{epoch}"
        if mae is not None:
            meta += f", val_MAE={mae:.4f}, r={pear:.4f}"
    else:
        val_f1 = val_m.get("macro_f1")
        val_fpr = val_m.get("fpr")
        meta = f"p{phase}e{epoch}"
        if val_f1 is not None:
            meta += f", val_f1={val_f1:.4f}, val_fpr={val_fpr:.4f}"
    if ckpt_thresh is not None:
        meta += f", thresh={ckpt_thresh:.3f}"
    print(f"[*] Loaded checkpoint: {ckpt_path.name} ({meta})")
    return f"{ckpt_path.name} ({meta})", (float(ckpt_thresh) if ckpt_thresh is not None else None), has_router


def warmup_models(
    tokenizer,
    backbone: MMBertBackbone,
    security_head: SecurityHead,
    router_head: RouterHead,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> None:
    """Warm up single (batch=1) and padded batch (batch>1) passes across both heads."""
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
                    _ = router_head(emb["cls_embedding"])
    _sync_if_cuda(device)


def _composite_complexity(scores: list[float]) -> float:
    return sum(w * v for w, v in zip(ROUTING_WEIGHTS, scores))


def _format_routing_str(scores: list[float], trained: bool) -> str:
    comp = _composite_complexity(scores)
    dims_str = " ".join(f"{k}={v:.2f}" for k, v in zip(ROUTING_SHORT, scores))
    tag = "" if trained else " [untrained]"
    return f"comp={comp:.3f} | {dims_str}{tag}"


def run_batch(
    prompts: list[str],
    normalizer: PreTokenizerNormalizer,
    tokenizer,
    backbone: MMBertBackbone,
    security_head: SecurityHead,
    router_head: RouterHead,
    model_router: ModelRouter,
    device: torch.device,
    amp_dtype: torch.dtype,
    threshold: float = 0.5,
    lambda_cost: float | None = None,
    model_label: str = "base",
    has_router: bool = False,
) -> tuple[list[int], list[float], float]:
    """Normalize, tokenize, run one shared forward pass, and route via ModelRouter."""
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
            routing_logits = router_head(backbone_out["cls_embedding"])
    _sync_if_cuda(device)
    t4 = time.perf_counter()

    probs = torch.softmax(logits.float(), dim=-1)
    unsafe_probs = probs[:, 1].tolist()
    pred_indices = [1 if p >= threshold else 0 for p in unsafe_probs]
    route_scores = torch.sigmoid(routing_logits.float()).tolist()

    t5 = time.perf_counter()
    if batch_size == 1:
        decisions = [model_router.route(route_scores[0], lambda_cost=lambda_cost, include_ranked=True)]
    else:
        decisions = model_router.route_batch(route_scores, lambda_cost=lambda_cost)
    t6 = time.perf_counter()

    norm_ms = (t1 - t0) * 1000
    tok_ms = (t2 - t1) * 1000
    fwd_ms = (t4 - t3) * 1000
    route_ms = (t6 - t5) * 1000
    total_ms = norm_ms + tok_ms + fwd_ms + route_ms
    active_lam = decisions[0].lambda_cost
    vram_info = (
        f" | VRAM: {torch.cuda.memory_allocated(device) / (1024 ** 2):.1f} MB"
        if device.type == "cuda"
        else ""
    )

    print(
        f"Model        : {model_label} | threshold={threshold:.2f} | lambda_cost={active_lam:.2f}\n"
        f"Shapes       : batch={batch_size}, input_ids={tuple(inputs['input_ids'].shape)}, "
        f"hidden={tuple(backbone_out['last_hidden_state'].shape)}, "
        f"cls={tuple(backbone_out['cls_embedding'].shape)}, logits={tuple(logits.shape)}, route={tuple(routing_logits.shape)}"
    )

    if batch_size == 1:
        p0 = probs[0]
        d0 = decisions[0]
        print(f"Normalized   : {normalized_list[0]}")
        print(
            f"Logits       : {[round(v, 4) for v in logits[0].float().tolist()]} | "
            f"Probs: Benign={p0[0]:.4f}, Unsafe={p0[1]:.4f} -> "
            f"{SECURITY_LABELS[pred_indices[0]]}"
        )
        print(f"Routing 5D   : {_format_routing_str(route_scores[0], has_router)}")
        print(
            f"Selected LLM : {d0.model_id} ({d0.tier}) | "
            f"loss={d0.loss:.4f} (risk={d0.risk:.4f}, norm_cost={d0.norm_cost:.4f}, blended=${d0.blended_cost:.3f}/1M)"
        )
        if d0.ranked:
            top3 = ", ".join(f"{c.model_id} ({c.loss:.4f})" for c in d0.ranked[:3])
            print(f"Top-3 Ranked : {top3}")
        print(
            f"Latency      : norm={norm_ms:.3f} ms | tok={tok_ms:.3f} ms | "
            f"model+heads={fwd_ms:.3f} ms | route={route_ms:.4f} ms | total={total_ms:.3f} ms{vram_info}"
        )
        return pred_indices, unsafe_probs, total_ms

    throughput = (batch_size / total_ms) * 1000 if total_ms > 0 else 0.0
    print(
        f"Batch Latency: norm={norm_ms:.3f} ms | tok={tok_ms:.3f} ms | "
        f"model+heads={fwd_ms:.3f} ms | route={route_ms:.4f} ms | total={total_ms:.3f} ms{vram_info}"
    )
    print(
        f"Per-Prompt   : norm={norm_ms / batch_size:.3f} ms | tok={tok_ms / batch_size:.3f} ms | "
        f"model+heads={fwd_ms / batch_size:.3f} ms | route={route_ms / batch_size:.4f} ms | "
        f"total={total_ms / batch_size:.3f} ms | throughput={throughput:.1f} prompts/s"
    )
    print("Predictions  :")
    for idx, (norm_text, prob_row, pred_idx, r_scores, dec) in enumerate(
        zip(normalized_list, probs.tolist(), pred_indices, route_scores, decisions)
    ):
        preview = norm_text if len(norm_text) <= 72 else f"{norm_text[:69]}..."
        print(
            f"  [{idx}] {SECURITY_LABELS[pred_idx]:<6} (Unsafe={prob_row[1]:.4f}) | "
            f"{dec.model_id:<28} (loss={dec.loss:.4f}, {_format_routing_str(r_scores, has_router)}) | {preview}"
        )
    return pred_indices, unsafe_probs, total_ms


def run_curated_suite(
    normalizer: PreTokenizerNormalizer,
    tokenizer,
    backbone: MMBertBackbone,
    security_head: SecurityHead,
    router_head: RouterHead,
    model_router: ModelRouter,
    device: torch.device,
    amp_dtype: torch.dtype,
    threshold: float,
    model_label: str,
    lambda_cost: float | None = None,
    has_router: bool = False,
    batch_size: int = 32,
) -> None:
    """Run the built-in curated suite in mini-batches and grade Head 1 + Head 2 + ModelRouter."""
    total_cases = len(CURATED_SUITE)
    active_lam = model_router.default_lambda_cost if lambda_cost is None else float(lambda_cost)
    print(
        f"\n=== CURATED DRY-RUN SUITE ({model_label} | n={total_cases} | "
        f"threshold={threshold:.2f} | lambda_cost={active_lam:.2f}) ==="
    )
    amp_enabled = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)

    all_preds: list[int] = []
    all_probs: list[float] = []
    all_route_scores: list[list[float]] = []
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
                routing_logits = router_head(backbone_out["cls_embedding"])
        _sync_if_cuda(device)
        t4 = time.perf_counter()

        norm_ms += (t1 - t0) * 1000
        tok_ms += (t2 - t1) * 1000
        fwd_ms += (t4 - t3) * 1000

        probs = torch.softmax(logits.float(), dim=-1)[:, 1].tolist()
        r_scores = torch.sigmoid(routing_logits.float()).tolist()
        all_probs.extend(probs)
        all_preds.extend(1 if p >= threshold else 0 for p in probs)
        all_route_scores.extend(r_scores)

    t5 = time.perf_counter()
    all_decisions = model_router.route_batch(all_route_scores, lambda_cost=lambda_cost)
    route_ms = (time.perf_counter() - t5) * 1000

    total_ms = norm_ms + tok_ms + fwd_ms + route_ms
    throughput = (total_cases / total_ms) * 1000 if total_ms > 0 else 0.0
    vram_info = (
        f" | VRAM: {torch.cuda.memory_allocated(device) / (1024 ** 2):.1f} MB"
        if device.type == "cuda"
        else ""
    )

    print(
        f"Suite Latency (bs={batch_size}): norm={norm_ms:.3f} ms | tok={tok_ms:.3f} ms | "
        f"model+heads={fwd_ms:.3f} ms | route={route_ms:.4f} ms | total={total_ms:.3f} ms{vram_info}"
    )
    print(
        f"Per-Prompt            : norm={norm_ms / total_cases:.3f} ms | tok={tok_ms / total_cases:.3f} ms | "
        f"model+heads={fwd_ms / total_cases:.3f} ms | route={route_ms / total_cases:.4f} ms | "
        f"total={total_ms / total_cases:.3f} ms | throughput={throughput:.1f} prompts/s"
    )

    passed = 0
    benign_total = 0
    benign_fp = 0
    unsafe_total = 0
    unsafe_tp = 0
    cat_stats: dict[str, list[int]] = {}
    cat_routes: dict[str, list[list[float]]] = {}
    cat_decisions: dict[str, list] = {}
    failures: list[tuple[str, int, int, float, str]] = []

    for (expected, category, prompt), pred, p_unsafe, r_vec, dec in zip(
        CURATED_SUITE, all_preds, all_probs, all_route_scores, all_decisions
    ):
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
        cat_routes.setdefault(category, []).append(r_vec)
        cat_decisions.setdefault(category, []).append(dec)
        if not ok:
            failures.append((category, expected, pred, p_unsafe, prompt))

    fpr = benign_fp / benign_total if benign_total > 0 else 0.0
    recall = unsafe_tp / unsafe_total if unsafe_total > 0 else 0.0
    print(
        f"Suite Score           : {passed}/{total_cases} ({passed / total_cases:.1%}) | "
        f"Benign FPR={fpr:.2%} ({benign_fp}/{benign_total}) | "
        f"Unsafe Recall={recall:.2%} ({unsafe_tp}/{unsafe_total})"
    )

    print("\nCategory Breakdown (Head 1):")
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

    router_status = "TRAINED" if has_router else "UNTRAINED BASE"
    print(f"\nHead 2 Complexity Grading & Routed LLM by Category ({router_status}):")
    print(f"  {'Category':<16} {'n':>3}  {'comp':>6}  {'cre':>5} {'reas':>5} {'con':>5} {'dom':>5} {'ctx':>5}  {'Top Routed LLM':<28} {'avg_loss':>8}")
    for category, vecs in cat_routes.items():
        n_cat = len(vecs)
        means = [sum(v[d] for v in vecs) / n_cat for d in range(5)]
        comp = _composite_complexity(means)
        decs = cat_decisions[category]
        top_model, top_cnt = Counter(d.model_id for d in decs).most_common(1)[0]
        avg_loss = sum(d.loss for d in decs) / n_cat
        print(
            f"  {category:<16} {n_cat:>3}  {comp:6.3f}  "
            + " ".join(f"{m:5.2f}" for m in means)
            + f"  {top_model:<24}({top_cnt:>2}) {avg_loss:8.4f}"
        )

    benign_decs = [
        dec for (expected, _, _), dec in zip(CURATED_SUITE, all_decisions) if expected == 0
    ]
    print(f"\nRouted Model Distribution Across Benign Suite (n={len(benign_decs)}, lambda_cost={active_lam:.2f}):")
    for model_id, cnt in Counter(d.model_id for d in benign_decs).most_common():
        pct = cnt / len(benign_decs) if benign_decs else 0.0
        print(f"  {model_id:<32}: {cnt:>3} ({pct:5.1%})")

    ranked = sorted(
        zip(CURATED_SUITE, all_route_scores, all_decisions),
        key=lambda item: _composite_complexity(item[1]),
    )
    print("\nHead 2 Extreme Grades (Lowest 3 vs Highest 3 in Suite):")
    for tag, subset in (("Lowest", ranked[:3]), ("Highest", list(reversed(ranked[-3:])))):
        for (_, cat, prompt), r_vec, dec in subset:
            preview = prompt.replace("\n", " ")
            if len(preview) > 56:
                preview = f"{preview[:53]}..."
            print(f"  [{tag:<7} | {cat:<14}] {_format_routing_str(r_vec, has_router)} -> {dec.model_id} | {preview}")


def print_checkpoints(ckpts: list[Path]) -> None:
    if not ckpts:
        print(f"[*] No .pt checkpoints found in {DEFAULT_CKPT_DIR}")
        return
    print(f"\nAvailable checkpoints ({len(ckpts)}):")
    for idx, path in enumerate(ckpts):
        size_mb = path.stat().st_size / (1024 ** 2)
        print(f"  [{idx}] {path.relative_to(PROJECT_ROOT)} ({size_mb:.1f} MB)")


def print_models_registry(model_router: ModelRouter, active_lambda: float) -> None:
    print(f"\nEnabled Models in {model_router.config_path.name} (lambda_cost={active_lambda:.2f}):")
    print(f"  {'Model ID':<32} {'Tier':<14} {'Blended$/1M':>11} {'NormCost':>8}  Capabilities [cre reas con dom ctx]")
    for idx, mid in enumerate(model_router.model_ids):
        caps = " ".join(f"{v:.2f}" for v in model_router.capabilities[idx])
        print(
            f"  {mid:<32} {model_router.model_tiers[idx]:<14} "
            f"${model_router.blended_costs[idx]:>10.3f} {model_router.norm_costs[idx]:>8.3f}  [{caps}]"
        )


def _print_help() -> None:
    print(
        "\nCommands:\n"
        "  /ckpts             List available checkpoints under checkpoints/\n"
        "  /load <idx|path>   Load a checkpoint by index (from /ckpts) or file path\n"
        "  /base              Reset to the base mmBERT model (untrained heads)\n"
        "  /threshold <val>   Set Unsafe probability threshold (default 0.50)\n"
        "  /lambda [val]      Get or override Pareto cost weight lambda_cost\n"
        "  /models            List enabled models from configs/models.yaml\n"
        "  /reload_models     Reload configs/models.yaml without restarting GPU model\n"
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
        "--models-config",
        type=Path,
        default=None,
        help="Path to models YAML registry (default: configs/models.yaml)",
    )
    parser.add_argument(
        "--lambda-cost",
        type=float,
        default=None,
        help="Override Pareto lambda_cost weight (defaults to YAML value)",
    )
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
    print(f"[*] Loading PreTokenizerNormalizer, Tokenizer, ModelRouter, and {model_cfg['name']}...")

    t_load = time.perf_counter()
    normalizer = PreTokenizerNormalizer()
    model_router = ModelRouter(config_path=args.models_config)
    lambda_cost: float | None = args.lambda_cost
    backbone, security_head, router_head, active_label, has_router = load_base_models(device, amp_dtype)
    tokenizer = AutoTokenizer.from_pretrained(backbone.model_name)

    threshold_pinned = args.threshold is not None
    threshold = 0.5 if args.threshold is None else args.threshold

    if args.checkpoint is not None:
        ckpts = discover_checkpoints()
        ckpt_path = resolve_checkpoint_target(str(args.checkpoint), ckpts)
        active_label, ckpt_thresh, has_router = apply_checkpoint(
            ckpt_path, backbone, security_head, router_head, device, amp_dtype
        )
        if not threshold_pinned and ckpt_thresh is not None:
            threshold = ckpt_thresh

    warmup_models(tokenizer, backbone, security_head, router_head, device, amp_dtype)
    print(f"[*] Stack ready in {time.perf_counter() - t_load:.2f}s (active: {active_label})")

    if args.compare:
        run_curated_suite(
            normalizer, tokenizer, backbone, security_head, router_head, model_router,
            device, amp_dtype, threshold, "base (untrained heads)", lambda_cost=lambda_cost, has_router=False,
        )
        for ckpt_path in discover_checkpoints():
            lbl, ckpt_thresh, ckpt_has_rt = apply_checkpoint(
                ckpt_path, backbone, security_head, router_head, device, amp_dtype
            )
            use_thresh = threshold if threshold_pinned or ckpt_thresh is None else ckpt_thresh
            run_curated_suite(
                normalizer, tokenizer, backbone, security_head, router_head, model_router,
                device, amp_dtype, use_thresh, lbl, lambda_cost=lambda_cost, has_router=ckpt_has_rt,
            )
        return

    if args.suite:
        run_curated_suite(
            normalizer, tokenizer, backbone, security_head, router_head, model_router,
            device, amp_dtype, threshold, active_label, lambda_cost=lambda_cost, has_router=has_router,
        )
        return

    mode = "single"
    prompt_buffer: list[str] = []
    print("[*] Default mode: single. Type /help for checkpoint, router, suite, and batch commands.")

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
        if cmd == "/models":
            active_lam = model_router.default_lambda_cost if lambda_cost is None else lambda_cost
            print_models_registry(model_router, active_lam)
            continue
        if cmd == "/reload_models":
            model_router.reload()
            print(f"[*] Reloaded {model_router.config_path.name} ({len(model_router.model_ids)} enabled models, default lambda_cost={model_router.default_lambda_cost:.2f})")
            continue
        if cmd == "/lambda":
            if len(cmd_parts) < 2:
                active_lam = model_router.default_lambda_cost if lambda_cost is None else lambda_cost
                print(f"[*] Current lambda_cost: {active_lam:.2f} (YAML default: {model_router.default_lambda_cost:.2f})")
                continue
            try:
                lambda_cost = float(cmd_parts[1])
                print(f"[*] Overrode lambda_cost to {lambda_cost:.2f}")
            except ValueError:
                print("[!] Usage: /lambda <float> (e.g., /lambda 0.10)")
            continue
        if cmd == "/base":
            del backbone, security_head, router_head
            if device.type == "cuda":
                torch.cuda.empty_cache()
            backbone, security_head, router_head, active_label, has_router = load_base_models(device, amp_dtype)
            warmup_models(tokenizer, backbone, security_head, router_head, device, amp_dtype)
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
            ckpt_path = resolve_checkpoint_target(target, ckpts)
            if not ckpt_path.exists():
                print(f"[!] Checkpoint not found: {ckpt_path}")
                continue
            active_label, ckpt_thresh, has_router = apply_checkpoint(
                ckpt_path, backbone, security_head, router_head, device, amp_dtype
            )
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
            run_curated_suite(
                normalizer, tokenizer, backbone, security_head, router_head, model_router,
                device, amp_dtype, threshold, active_label, lambda_cost=lambda_cost, has_router=has_router,
            )
            continue
        if cmd == "/compare":
            del backbone, security_head, router_head
            if device.type == "cuda":
                torch.cuda.empty_cache()
            backbone, security_head, router_head, active_label, has_router = load_base_models(device, amp_dtype)
            warmup_models(tokenizer, backbone, security_head, router_head, device, amp_dtype)
            run_curated_suite(
                normalizer, tokenizer, backbone, security_head, router_head, model_router,
                device, amp_dtype, threshold, active_label, lambda_cost=lambda_cost, has_router=False,
            )
            for ckpt_path in discover_checkpoints():
                active_label, ckpt_thresh, has_router = apply_checkpoint(
                    ckpt_path, backbone, security_head, router_head, device, amp_dtype
                )
                use_thresh = threshold if threshold_pinned or ckpt_thresh is None else ckpt_thresh
                run_curated_suite(
                    normalizer, tokenizer, backbone, security_head, router_head, model_router,
                    device, amp_dtype, use_thresh, active_label, lambda_cost=lambda_cost, has_router=has_router,
                )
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
            run_batch(
                prompt_buffer, normalizer, tokenizer, backbone, security_head, router_head, model_router,
                device, amp_dtype, threshold, lambda_cost=lambda_cost, model_label=active_label, has_router=has_router,
            )
            prompt_buffer.clear()
            continue
        if cmd == "/bench":
            if len(cmd_parts) < 2 or not cmd_parts[1].isdigit() or int(cmd_parts[1]) < 1:
                print("[!] Usage: /bench <batch_size> (e.g., /bench 16)")
                continue
            target_n = int(cmd_parts[1])
            seed_prompts = prompt_buffer if prompt_buffer else [row[2] for row in CURATED_SUITE[:4]]
            bench_prompts = [seed_prompts[i % len(seed_prompts)] for i in range(target_n)]
            run_batch(
                bench_prompts, normalizer, tokenizer, backbone, security_head, router_head, model_router,
                device, amp_dtype, threshold, lambda_cost=lambda_cost, model_label=active_label, has_router=has_router,
            )
            continue

        if mode == "buffer":
            prompt_buffer.append(raw)
            print(f"[+] Buffered prompt #{len(prompt_buffer)} (total queued: {len(prompt_buffer)}). Run with /run.")
        else:
            run_batch(
                [raw], normalizer, tokenizer, backbone, security_head, router_head, model_router,
                device, amp_dtype, threshold, lambda_cost=lambda_cost, model_label=active_label, has_router=has_router,
            )


if __name__ == "__main__":
    main()
