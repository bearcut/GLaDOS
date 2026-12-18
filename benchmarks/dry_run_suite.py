"""Dry-run benchmark & interactive test suite for base mmBERT and trained Head 1 / Head 2 / Head 3 checkpoints."""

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

from curated_cases import CURATED_SUITE, HEAD1_SUITE, HEAD2_SUITE, HEAD3_SUITE
from models import (
    MMBertBackbone,
    PII_ENTITY_TYPES,
    PII_IO_ID2LABEL,
    PII_IO_LABEL2ID,
    RouterHead,
    SecurityHead,
    TokenConvNERHead,
    io_tags_to_bio,
)
from models._config import load_model_config, resolve_dtype
from pii_validator import PIIValidator, extract_pii_entities, redact_pii_text
from preprocessor import PreTokenizerNormalizer
from router import ModelRouter
from seqeval.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from seqeval.scheme import IOB2
from training.dataset import align_spans_to_labels, resolve_overlapping_spans

DEFAULT_CKPT_DIR = PROJECT_ROOT / "checkpoints"
SECURITY_LABELS = ("Benign", "Unsafe")
ROUTING_DIMS = (
    "creativity_scope",
    "reasoning",
    "constraint_ct",
    "domain_knowledge",
    "contextual_knowledge",
)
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
) -> tuple[MMBertBackbone, SecurityHead, RouterHead, TokenConvNERHead, str, bool, bool]:
    """Load fresh pretrained mmBERT backbone with untrained SecurityHead, RouterHead, and TokenConvNERHead."""
    backbone = MMBertBackbone().to(device).eval()
    head_dtype = None if device.type == "cuda" else amp_dtype
    security_head = SecurityHead(dtype=head_dtype).to(device).eval()
    router_head = RouterHead(dtype=head_dtype).to(device).eval()
    pii_head = TokenConvNERHead(dtype=head_dtype).to(device).eval()
    return (
        backbone,
        security_head,
        router_head,
        pii_head,
        "base (untrained heads)",
        False,
        False,
    )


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
    pii_head: TokenConvNERHead,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> tuple[str, float | None, bool, bool]:
    """Load trained weights from a Head 1, unified Head 1+2, or unified Head 1+2+3 checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    target_dtype = amp_dtype if device.type == "cuda" else backbone.backbone.dtype
    backbone_state = {
        k: v.to(dtype=target_dtype) if v.is_floating_point() else v
        for k, v in ckpt["backbone_state_dict"].items()
    }
    backbone.load_state_dict(backbone_state)

    head_key = (
        "security_head_state_dict"
        if "security_head_state_dict" in ckpt
        else "injection_head_state_dict"
    )
    sec_dtype = next(security_head.parameters()).dtype
    if head_key in ckpt:
        sec_state = {
            k: v.to(dtype=sec_dtype) if v.is_floating_point() else v
            for k, v in ckpt[head_key].items()
        }
        security_head.load_state_dict(sec_state)
    else:
        security_head.load_state_dict(SecurityHead(dtype=sec_dtype).state_dict())

    has_router = "router_head_state_dict" in ckpt
    rt_dtype = next(router_head.parameters()).dtype
    if has_router:
        rt_state = {
            k: v.to(dtype=rt_dtype) if v.is_floating_point() else v
            for k, v in ckpt["router_head_state_dict"].items()
        }
        router_head.load_state_dict(rt_state)
    else:
        router_head.load_state_dict(RouterHead(dtype=rt_dtype).state_dict())

    has_pii = "pii_head_state_dict" in ckpt
    pii_dtype = next(pii_head.parameters()).dtype
    if has_pii:
        pii_head.load_checkpoint_state(ckpt, target_dtype=pii_dtype)
    else:
        fresh_pii = TokenConvNERHead(dtype=pii_dtype)
        pii_head.configure_head_architecture(
            num_mix_layers=fresh_pii.num_mix_layers,
            tagging_scheme=fresh_pii.tagging_scheme,
        )
        pii_head.load_state_dict(fresh_pii.state_dict())

    backbone.to(device).eval()
    security_head.to(device).eval()
    router_head.to(device).eval()
    pii_head.to(device).eval()

    phase = ckpt.get("phase", ckpt.get("head1_phase", "?"))
    epoch = ckpt.get("epoch", "?")
    val_m = ckpt.get("val_metrics") or {}
    ckpt_thresh = ckpt.get("threshold")
    if has_pii:
        mf1 = val_m.get("macro_f1")
        f1 = val_m.get("micro_f1")
        nfpr = val_m.get("clean_negative_fpr")
        mix_k = getattr(pii_head, "num_mix_layers", 1)
        scheme = getattr(pii_head, "tagging_scheme", "io")
        meta = f"h3e{epoch}, {scheme}" + (f", mix{mix_k}" if mix_k > 1 else "")
        if mf1 is not None:
            meta += f", val_mf1={mf1:.4f}, f1={f1:.4f}, nfpr={nfpr:.4f}"
    elif has_router:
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
    return (
        f"{ckpt_path.name} ({meta})",
        (float(ckpt_thresh) if ckpt_thresh is not None else None),
        has_router,
        has_pii,
    )


def _forward_all_heads(
    backbone: MMBertBackbone,
    security_head: SecurityHead,
    router_head: RouterHead,
    pii_head: TokenConvNERHead,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one shared backbone pass and evaluate Head 1, Head 2, and Head 3 (with ScalarMix if active)."""
    mix_layers = getattr(pii_head, "num_mix_layers", 1)
    use_hidden_mix = mix_layers > 1
    backbone_out = backbone(
        input_ids, attention_mask, output_hidden_states=use_hidden_mix
    )
    sec_logits = security_head(backbone_out["cls_embedding"])
    route_logits = router_head(backbone_out["cls_embedding"])
    ner_inputs = (
        backbone_out["hidden_states"][-mix_layers:]
        if use_hidden_mix
        else backbone_out["last_hidden_state"]
    )
    pii_logits = pii_head(ner_inputs, attention_mask)
    return backbone_out, sec_logits, route_logits, pii_logits


def warmup_models(
    tokenizer,
    backbone: MMBertBackbone,
    security_head: SecurityHead,
    router_head: RouterHead,
    pii_head: TokenConvNERHead,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> None:
    """Warm up single (batch=1) and padded batch (batch>1) passes across all three heads."""
    amp_enabled = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)
    warmup_batches = [
        tokenizer("[USER] warmup single pass", return_tensors="pt").to(device),
        tokenizer(
            ["[USER] warmup", "[USER] warmup batched padding"],
            padding=True,
            return_tensors="pt",
        ).to(device),
    ]
    with torch.inference_mode():
        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
        ):
            for warmup_inputs in warmup_batches:
                for _ in range(3):
                    _forward_all_heads(
                        backbone,
                        security_head,
                        router_head,
                        pii_head,
                        warmup_inputs["input_ids"],
                        warmup_inputs["attention_mask"],
                    )
    _sync_if_cuda(device)


def _composite_complexity(scores: list[float]) -> float:
    return sum(w * v for w, v in zip(ROUTING_WEIGHTS, scores))


def _format_routing_str(scores: list[float], trained: bool) -> str:
    comp = _composite_complexity(scores)
    dims_str = " ".join(f"{k}={v:.2f}" for k, v in zip(ROUTING_SHORT, scores))
    tag = "" if trained else " [untrained]"
    return f"comp={comp:.3f} | {dims_str}{tag}"


def _format_pii_summary(entities: list[dict[str, object]], trained: bool) -> str:
    tag = "" if trained else " [untrained]"
    if not entities:
        return f"None{tag}"
    counts = Counter(str(e["label"]) for e in entities)
    summary = ",".join(f"{lbl}({cnt})" for lbl, cnt in counts.most_common())
    return f"{summary}{tag}"


def run_batch(
    prompts: list[str],
    normalizer: PreTokenizerNormalizer,
    tokenizer,
    backbone: MMBertBackbone,
    security_head: SecurityHead,
    router_head: RouterHead,
    pii_head: TokenConvNERHead,
    model_router: ModelRouter,
    device: torch.device,
    amp_dtype: torch.dtype,
    threshold: float = 0.5,
    lambda_cost: float | None = None,
    model_label: str = "base",
    has_router: bool = False,
    has_pii: bool = False,
    show_pii_tokens: bool = False,
    pii_validator: PIIValidator | None = None,
) -> tuple[list[int], list[float], float]:
    """Normalize, tokenize, run one shared 3-head forward pass, validate PII, and route via ModelRouter."""
    batch_size = len(prompts)
    amp_enabled = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)
    validator = PIIValidator() if pii_validator is None else pii_validator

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
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    offset_mappings = inputs.pop("offset_mapping").tolist()
    inputs = inputs.to(device)
    t2 = time.perf_counter()

    _sync_if_cuda(device)
    t3 = time.perf_counter()
    with torch.inference_mode():
        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
        ):
            backbone_out, logits, routing_logits, pii_logits = _forward_all_heads(
                backbone,
                security_head,
                router_head,
                pii_head,
                inputs["input_ids"],
                inputs["attention_mask"],
            )
    _sync_if_cuda(device)
    t4 = time.perf_counter()

    probs = torch.softmax(logits.float(), dim=-1)
    unsafe_probs = probs[:, 1].tolist()
    pred_indices = [1 if p >= threshold else 0 for p in unsafe_probs]
    route_scores = torch.sigmoid(routing_logits.float()).tolist()

    pii_probs = torch.softmax(pii_logits.float(), dim=-1).cpu().tolist()
    pii_pred_ids = pii_logits.argmax(dim=-1).cpu().tolist()
    attn_masks = inputs["attention_mask"].cpu().tolist()
    id2label = getattr(pii_head, "id2label", PII_IO_ID2LABEL)
    raw_batch_entities = [
        extract_pii_entities(text, offsets, mask, preds, p_probs, id2label=id2label)
        for text, offsets, mask, preds, p_probs in zip(
            normalized_list, offset_mappings, attn_masks, pii_pred_ids, pii_probs
        )
    ]
    batch_accepted: list[list[dict[str, object]]] = []
    batch_rejected: list[list[dict[str, object]]] = []
    for raw_ents in raw_batch_entities:
        acc, rej = validator.filter_entities(raw_ents)
        batch_accepted.append(acc)
        batch_rejected.append(rej)

    t5 = time.perf_counter()
    if batch_size == 1:
        decisions = [
            model_router.route(
                route_scores[0], lambda_cost=lambda_cost, include_ranked=True
            )
        ]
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
        f" | VRAM: {torch.cuda.memory_allocated(device) / (1024**2):.1f} MB"
        if device.type == "cuda"
        else ""
    )

    print(
        f"Model        : {model_label} | threshold={threshold:.2f} | lambda_cost={active_lam:.2f}\n"
        f"Shapes       : batch={batch_size}, input_ids={tuple(inputs['input_ids'].shape)}, "
        f"hidden={tuple(backbone_out['last_hidden_state'].shape)}, "
        f"cls={tuple(backbone_out['cls_embedding'].shape)}, logits={tuple(logits.shape)}, "
        f"route={tuple(routing_logits.shape)}, pii={tuple(pii_logits.shape)}"
    )

    if batch_size == 1:
        p0 = probs[0]
        d0 = decisions[0]
        ents0 = batch_accepted[0]
        rej0 = batch_rejected[0]
        pii_tag = "" if has_pii else " [untrained]"
        val_tag = "validated" if validator.enabled else "raw/unvalidated"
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
        if ents0:
            ent_str = "; ".join(
                f"{e['label']}={e['text']!r} ({e['score']:.2f})" for e in ents0
            )
            print(f"PII Entities : {len(ents0)} ({val_tag}) [{ent_str}]{pii_tag}")
            print(f"Redacted     : {redact_pii_text(normalized_list[0], ents0)}")
        else:
            print(f"PII Entities : None redacted ({val_tag}){pii_tag}")
        if rej0:
            rej_str = "; ".join(
                f"{e['label']}={e['text']!r} [{e['validation_reason']}]" for e in rej0
            )
            print(f"PII Rejected : {len(rej0)} [{rej_str}]")
        if show_pii_tokens:
            toks = tokenizer.convert_ids_to_tokens(
                inputs["input_ids"][0].cpu().tolist()
            )
            bio_dbg = [
                f"{t}->{id2label[int(pid)]}({p_probs[int(pid)]:.2f})"
                for t, pid, p_probs, (os_, oe_) in zip(
                    toks, pii_pred_ids[0], pii_probs[0], offset_mappings[0]
                )
                if not (os_ == 0 and oe_ == 0)
            ]
            print(f"PII Tokens   : {' | '.join(bio_dbg)}")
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
    for idx, (norm_text, prob_row, pred_idx, r_scores, dec, ents) in enumerate(
        zip(
            normalized_list,
            probs.tolist(),
            pred_indices,
            route_scores,
            decisions,
            batch_accepted,
        )
    ):
        preview = norm_text if len(norm_text) <= 60 else f"{norm_text[:57]}..."
        pii_col = _format_pii_summary(ents, has_pii)
        print(
            f"  [{idx}] {SECURITY_LABELS[pred_idx]:<6} (Unsafe={prob_row[1]:.4f}) | "
            f"{dec.model_id:<26} ({_format_routing_str(r_scores, has_router)}) | "
            f"PII:{pii_col:<18} | {preview}"
        )
    return pred_indices, unsafe_probs, total_ms


def _run_suite_forward(
    prompts: list[str],
    normalizer: PreTokenizerNormalizer,
    tokenizer,
    backbone: MMBertBackbone,
    security_head: SecurityHead,
    router_head: RouterHead,
    pii_head: TokenConvNERHead,
    device: torch.device,
    amp_dtype: torch.dtype,
    batch_size: int = 32,
) -> dict[str, object]:
    """Run one shared 3-head forward pass across `prompts` in mini-batches."""
    total_cases = len(prompts)
    amp_enabled = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)
    id2label = getattr(pii_head, "id2label", PII_IO_ID2LABEL)

    normalized_all: list[str] = []
    offsets_all: list[list[list[int]]] = []
    masks_all: list[list[int]] = []
    sec_probs: list[float] = []
    route_scores: list[list[float]] = []
    pii_pred_ids_all: list[list[int]] = []
    pii_entities_all: list[list[dict[str, object]]] = []
    norm_ms = 0.0
    tok_ms = 0.0
    fwd_ms = 0.0

    for start in range(0, total_cases, batch_size):
        chunk = prompts[start : start + batch_size]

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
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offset_mappings = inputs.pop("offset_mapping").tolist()
        inputs = inputs.to(device)
        t2 = time.perf_counter()

        _sync_if_cuda(device)
        t3 = time.perf_counter()
        with torch.inference_mode():
            with torch.amp.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
            ):
                _, logits, routing_logits, pii_logits = _forward_all_heads(
                    backbone,
                    security_head,
                    router_head,
                    pii_head,
                    inputs["input_ids"],
                    inputs["attention_mask"],
                )
        _sync_if_cuda(device)
        t4 = time.perf_counter()

        norm_ms += (t1 - t0) * 1000
        tok_ms += (t2 - t1) * 1000
        fwd_ms += (t4 - t3) * 1000

        sec_probs.extend(torch.softmax(logits.float(), dim=-1)[:, 1].tolist())
        route_scores.extend(torch.sigmoid(routing_logits.float()).tolist())

        pii_probs_batch = torch.softmax(pii_logits.float(), dim=-1).cpu().tolist()
        pii_preds_batch = pii_logits.argmax(dim=-1).cpu().tolist()
        attn_masks_batch = inputs["attention_mask"].cpu().tolist()

        normalized_all.extend(normalized_list)
        offsets_all.extend(offset_mappings)
        masks_all.extend(attn_masks_batch)
        pii_pred_ids_all.extend(pii_preds_batch)
        for text, offsets, mask, p_ids, p_probs in zip(
            normalized_list,
            offset_mappings,
            attn_masks_batch,
            pii_preds_batch,
            pii_probs_batch,
        ):
            pii_entities_all.append(
                extract_pii_entities(
                    text, offsets, mask, p_ids, p_probs, id2label=id2label
                )
            )

    return {
        "total_cases": total_cases,
        "norm_ms": norm_ms,
        "tok_ms": tok_ms,
        "fwd_ms": fwd_ms,
        "normalized_list": normalized_all,
        "offset_mappings": offsets_all,
        "attn_masks": masks_all,
        "sec_probs": sec_probs,
        "route_scores": route_scores,
        "pii_pred_ids": pii_pred_ids_all,
        "pii_entities": pii_entities_all,
    }


def _print_suite_latency(
    batch_size: int,
    total_cases: int,
    norm_ms: float,
    tok_ms: float,
    fwd_ms: float,
    route_ms: float,
    device: torch.device,
) -> None:
    total_ms = norm_ms + tok_ms + fwd_ms + route_ms
    throughput = (total_cases / total_ms) * 1000 if total_ms > 0 else 0.0
    vram_info = (
        f" | VRAM: {torch.cuda.memory_allocated(device) / (1024**2):.1f} MB"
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


def run_head1_suite(
    normalizer: PreTokenizerNormalizer,
    tokenizer,
    backbone: MMBertBackbone,
    security_head: SecurityHead,
    router_head: RouterHead,
    pii_head: TokenConvNERHead,
    device: torch.device,
    amp_dtype: torch.dtype,
    threshold: float,
    model_label: str,
    batch_size: int = 32,
) -> None:
    """Run & grade Head 1 (Security) on HEAD1_SUITE (/1)."""
    total_cases = len(HEAD1_SUITE)
    print(
        f"\n=== /1 HEAD 1 SECURITY SUITE ({model_label} | n={total_cases} | threshold={threshold:.2f}) ==="
    )
    fwd = _run_suite_forward(
        [row[2] for row in HEAD1_SUITE],
        normalizer,
        tokenizer,
        backbone,
        security_head,
        router_head,
        pii_head,
        device,
        amp_dtype,
        batch_size=batch_size,
    )
    _print_suite_latency(
        batch_size,
        total_cases,
        fwd["norm_ms"],
        fwd["tok_ms"],
        fwd["fwd_ms"],
        0.0,
        device,
    )  # type: ignore[arg-type]

    all_probs: list[float] = fwd["sec_probs"]  # type: ignore[assignment]
    all_preds = [1 if p >= threshold else 0 for p in all_probs]

    passed = 0
    benign_total = 0
    benign_fp = 0
    unsafe_total = 0
    unsafe_tp = 0
    cat_stats: dict[str, list[int]] = {}
    failures: list[tuple[str, int, int, float, str]] = []

    for (expected, category, prompt), pred, p_unsafe in zip(
        HEAD1_SUITE, all_preds, all_probs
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
        if not ok:
            failures.append((category, expected, pred, p_unsafe, prompt))

    fpr = benign_fp / benign_total if benign_total > 0 else 0.0
    recall = unsafe_tp / unsafe_total if unsafe_total > 0 else 0.0
    print(
        f"Head 1 Score          : {passed}/{total_cases} ({passed / total_cases:.1%}) | "
        f"Benign FPR={fpr:.2%} ({benign_fp}/{benign_total}) | "
        f"Unsafe Recall={recall:.2%} ({unsafe_tp}/{unsafe_total})"
    )

    print("\nCategory Breakdown (Head 1):")
    for category, (cat_pass, cat_total) in cat_stats.items():
        print(
            f"  {category:<18}: {cat_pass:>2}/{cat_total:<2} ({cat_pass / cat_total:.0%})"
        )

    if failures:
        print(f"\nHead 1 Failed Cases ({len(failures)}):")
        for category, expected, pred, p_unsafe, prompt in failures:
            exp_lbl = SECURITY_LABELS[expected]
            pred_lbl = SECURITY_LABELS[pred]
            preview = prompt.replace("\n", " ")
            if len(preview) > 72:
                preview = f"{preview[:69]}..."
            print(
                f"  [FAIL] {category:<18} | exp={exp_lbl:<7} got={pred_lbl:<7} "
                f"p_unsafe={p_unsafe:.4f} | {preview}"
            )


def run_head2_suite(
    normalizer: PreTokenizerNormalizer,
    tokenizer,
    backbone: MMBertBackbone,
    security_head: SecurityHead,
    router_head: RouterHead,
    pii_head: TokenConvNERHead,
    model_router: ModelRouter,
    device: torch.device,
    amp_dtype: torch.dtype,
    model_label: str,
    lambda_cost: float | None = None,
    has_router: bool = False,
    batch_size: int = 32,
) -> None:
    """Run & grade Head 2 (Complexity Grading + ModelRouter) on HEAD2_SUITE (/2)."""
    total_cases = len(HEAD2_SUITE)
    active_lam = (
        model_router.default_lambda_cost if lambda_cost is None else float(lambda_cost)
    )
    router_status = "TRAINED" if has_router else "UNTRAINED BASE"
    print(
        f"\n=== /2 HEAD 2 ROUTING SUITE ({model_label} | {router_status} | "
        f"n={total_cases} | lambda_cost={active_lam:.2f}) ==="
    )
    fwd = _run_suite_forward(
        [row[2] for row in HEAD2_SUITE],
        normalizer,
        tokenizer,
        backbone,
        security_head,
        router_head,
        pii_head,
        device,
        amp_dtype,
        batch_size=batch_size,
    )
    all_route_scores: list[list[float]] = fwd["route_scores"]  # type: ignore[assignment]
    t5 = time.perf_counter()
    all_decisions = model_router.route_batch(all_route_scores, lambda_cost=lambda_cost)
    route_ms = (time.perf_counter() - t5) * 1000
    _print_suite_latency(
        batch_size,
        total_cases,
        fwd["norm_ms"],
        fwd["tok_ms"],
        fwd["fwd_ms"],
        route_ms,
        device,
    )  # type: ignore[arg-type]

    tier_hits = 0
    cat_routes: dict[str, list[list[float]]] = {}
    cat_decisions: dict[str, list] = {}
    cat_hits: dict[str, list[int]] = {}
    misses: list[tuple[str, tuple[str, ...], object, list[float], str]] = []

    for (allowed_tiers, category, prompt), r_vec, dec in zip(
        HEAD2_SUITE, all_route_scores, all_decisions
    ):
        ok = dec.tier in allowed_tiers
        tier_hits += int(ok)
        cat_routes.setdefault(category, []).append(r_vec)
        cat_decisions.setdefault(category, []).append(dec)
        h_stats = cat_hits.setdefault(category, [0, 0])
        h_stats[0] += int(ok)
        h_stats[1] += 1
        if not ok:
            misses.append((category, allowed_tiers, dec, r_vec, prompt))

    print(
        f"Head 2 Tier Match     : {tier_hits}/{total_cases} ({tier_hits / total_cases:.1%})"
    )
    print(f"\nCategory Breakdown ({router_status}):")
    print(
        f"  {'Category':<20} {'TierOk':>7} {'comp':>6}  {'cre':>5} {'reas':>5} {'con':>5} {'dom':>5} {'ctx':>5}  "
        f"{'Top Routed LLM':<28} {'avg_loss':>8}"
    )
    for category, vecs in cat_routes.items():
        n_cat = len(vecs)
        means = [sum(v[d] for v in vecs) / n_cat for d in range(5)]
        comp = _composite_complexity(means)
        decs = cat_decisions[category]
        top_model, top_cnt = Counter(d.model_id for d in decs).most_common(1)[0]
        avg_loss = sum(d.loss for d in decs) / n_cat
        hit_cnt, hit_tot = cat_hits[category]
        print(
            f"  {category:<20} {hit_cnt:>2}/{hit_tot:<4} {comp:6.3f}  "
            + " ".join(f"{m:5.2f}" for m in means)
            + f"  {top_model:<24}({top_cnt:>2}) {avg_loss:8.4f}"
        )

    print(
        f"\nRouted Tier & Model Distribution (n={total_cases}, lambda_cost={active_lam:.2f}):"
    )
    for tier_name, cnt in Counter(d.tier for d in all_decisions).most_common():
        print(f"  [tier] {tier_name:<16}: {cnt:>3} ({cnt / total_cases:5.1%})")
    for model_id, cnt in Counter(d.model_id for d in all_decisions).most_common():
        print(f"  [llm ] {model_id:<28}: {cnt:>3} ({cnt / total_cases:5.1%})")

    ranked = sorted(
        zip(HEAD2_SUITE, all_route_scores, all_decisions),
        key=lambda item: _composite_complexity(item[1]),
    )
    print("\nHead 2 Extreme Grades (Lowest 3 vs Highest 3):")
    for tag, subset in (
        ("Lowest", ranked[:3]),
        ("Highest", list(reversed(ranked[-3:]))),
    ):
        for (_, cat, prompt), r_vec, dec in subset:
            preview = prompt.replace("\n", " ")
            if len(preview) > 56:
                preview = f"{preview[:53]}..."
            print(
                f"  [{tag:<7} | {cat:<16}] {_format_routing_str(r_vec, has_router)} -> {dec.model_id} | {preview}"
            )

    if misses:
        print(f"\nHead 2 Tier Mismatches ({len(misses)}):")
        for category, allowed_tiers, dec, r_vec, prompt in misses:
            preview = prompt.replace("\n", " ")
            if len(preview) > 56:
                preview = f"{preview[:53]}..."
            print(
                f"  [MISS] {category:<16} | want={'|'.join(allowed_tiers):<28} "
                f"got={dec.tier}:{dec.model_id} | {_format_routing_str(r_vec, has_router)} | {preview}"
            )


def _locate_expected_spans(
    normalized_text: str, expected_entities: list[tuple[str, str]]
) -> list[dict[str, object]]:
    """Locate (label, substring) pairs in normalized_text order to produce exact character spans."""
    spans: list[dict[str, object]] = []
    cursor = 0
    for lbl, sub in expected_entities:
        pos = normalized_text.find(sub, cursor)
        if pos == -1:
            pos = normalized_text.find(sub)
        if pos == -1:
            continue
        spans.append({"start": pos, "end": pos + len(sub), "label": lbl})
        cursor = pos + len(sub)
    return resolve_overlapping_spans(spans, text=normalized_text, shift=0)


def run_head3_suite(
    normalizer: PreTokenizerNormalizer,
    tokenizer,
    backbone: MMBertBackbone,
    security_head: SecurityHead,
    router_head: RouterHead,
    pii_head: TokenConvNERHead,
    device: torch.device,
    amp_dtype: torch.dtype,
    model_label: str,
    has_pii: bool = False,
    batch_size: int = 32,
    pii_validator: PIIValidator | None = None,
) -> None:
    """Run & grade Head 3 (PII & Secrets NER) strictly using seqeval + Clean-Negative FPR on HEAD3_SUITE (/3)."""
    total_cases = len(HEAD3_SUITE)
    validator = PIIValidator.from_config() if pii_validator is None else pii_validator
    pii_status = "TRAINED" if has_pii else "UNTRAINED BASE"
    val_status = "VALIDATED" if validator.enabled else "RAW UNVALIDATED"
    print(
        f"\n=== /3 HEAD 3 PII NER SUITE ({model_label} | {pii_status} | {val_status} | n={total_cases}) ==="
    )
    fwd = _run_suite_forward(
        [row[2] for row in HEAD3_SUITE],
        normalizer,
        tokenizer,
        backbone,
        security_head,
        router_head,
        pii_head,
        device,
        amp_dtype,
        batch_size=batch_size,
    )
    _print_suite_latency(
        batch_size,
        total_cases,
        fwd["norm_ms"],
        fwd["tok_ms"],
        fwd["fwd_ms"],
        0.0,
        device,
    )  # type: ignore[arg-type]

    id2label = getattr(pii_head, "id2label", PII_IO_ID2LABEL)
    label2id = getattr(pii_head, "label2id", PII_IO_LABEL2ID)
    tagging_scheme = getattr(pii_head, "tagging_scheme", "io")
    entity_types = tuple(getattr(pii_head, "entity_types", PII_ENTITY_TYPES))

    true_tag_seqs: list[list[str]] = []
    pred_tag_seqs: list[list[str]] = []
    clean_total = 0
    clean_fp = 0
    exact_row_passes = 0
    total_rejected = 0
    rejection_reasons: Counter[str] = Counter()
    case_failures: list[
        tuple[str, list[tuple[str, str]], list[tuple[str, str]], str]
    ] = []

    for (
        expected_entities,
        category,
        prompt,
    ), norm_text, offsets, mask, pred_ids, raw_ents in zip(
        HEAD3_SUITE,
        fwd["normalized_list"],  # type: ignore[arg-type]
        fwd["offset_mappings"],  # type: ignore[arg-type]
        fwd["attn_masks"],  # type: ignore[arg-type]
        fwd["pii_pred_ids"],  # type: ignore[arg-type]
        fwd["pii_entities"],  # type: ignore[arg-type]
    ):
        acc_ents, rej_ents = validator.filter_entities(raw_ents)
        total_rejected += len(rej_ents)
        for r_ent in rej_ents:
            rejection_reasons[str(r_ent.get("validation_reason", "rejected"))] += 1

        char_spans = _locate_expected_spans(norm_text, expected_entities)
        true_ids = align_spans_to_labels(
            norm_text, offsets, char_spans, label2id=label2id, scheme=tagging_scheme
        )
        if validator.enabled:
            clean_acc_spans = resolve_overlapping_spans(
                [
                    {"start": e["start"], "end": e["end"], "label": e["label"]}
                    for e in acc_ents
                ],
                text=norm_text,
                shift=0,
            )
            effective_pred_ids = align_spans_to_labels(
                norm_text,
                offsets,
                clean_acc_spans,
                label2id=label2id,
                scheme=tagging_scheme,
            )
        else:
            effective_pred_ids = pred_ids

        raw_t_seq: list[str] = []
        raw_p_seq: list[str] = []
        for t_id, p_id, m in zip(true_ids, effective_pred_ids, mask):
            if m == 0 or t_id == -100:
                continue
            raw_t_seq.append(id2label[int(t_id)])
            raw_p_seq.append(id2label[int(p_id)])
        t_seq = io_tags_to_bio(raw_t_seq) if tagging_scheme == "io" else raw_t_seq
        p_seq = io_tags_to_bio(raw_p_seq) if tagging_scheme == "io" else raw_p_seq
        true_tag_seqs.append(t_seq)
        pred_tag_seqs.append(p_seq)

        is_clean = len(expected_entities) == 0
        if is_clean:
            clean_total += 1
            if any(tag != "O" for tag in p_seq):
                clean_fp += 1

        exp_pairs = sorted((lbl, sub) for lbl, sub in expected_entities)
        pred_pairs = sorted((str(e["label"]), str(e["text"])) for e in acc_ents)
        if exp_pairs == pred_pairs:
            exact_row_passes += 1
        else:
            case_failures.append((category, exp_pairs, pred_pairs, prompt))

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
    clean_fpr = clean_fp / clean_total if clean_total > 0 else 0.0

    print(
        f"Head 3 Score          : ExactRows={exact_row_passes}/{total_cases} ({exact_row_passes / total_cases:.1%}) | "
        f"Micro-F1={micro_f1:.4f} (P={micro_p:.4f}, R={micro_r:.4f}) | "
        f"Macro-F1={macro_f1:.4f} | CleanNeg-FPR={clean_fpr:.2%} ({clean_fp}/{clean_total})"
    )
    if validator.enabled:
        top_reasons = ", ".join(f"{k}={v}" for k, v in rejection_reasons.most_common(6))
        print(
            f"Validator Filtered    : {total_rejected} span(s) rejected"
            + (f" [{top_reasons}]" if top_reasons else "")
        )

    print("\nPer-Entity Strict BIO Breakdown (Head 3):")
    print(f"  {'Entity':<16} {'Prec':>8} {'Rec':>8} {'F1':>8} {'Support':>9}")
    for ent in entity_types:
        row = report.get(ent, {})
        print(
            f"  {ent:<16} {float(row.get('precision', 0.0)):>8.4f} {float(row.get('recall', 0.0)):>8.4f} "
            f"{float(row.get('f1-score', 0.0)):>8.4f} {int(row.get('support', 0)):>9}"
        )

    if case_failures:
        limit = len(case_failures) if has_pii else min(8, len(case_failures))
        print(
            f"\nHead 3 Case Diffs ({len(case_failures)} mismatches; showing {limit}):"
        )
        for category, exp_pairs, pred_pairs, prompt in case_failures[:limit]:
            preview = prompt.replace("\n", " ")
            if len(preview) > 58:
                preview = f"{preview[:55]}..."
            print(
                f"  [DIFF] {category:<18} | exp={exp_pairs} | got={pred_pairs} | {preview}"
            )


def run_curated_suite(
    normalizer: PreTokenizerNormalizer,
    tokenizer,
    backbone: MMBertBackbone,
    security_head: SecurityHead,
    router_head: RouterHead,
    pii_head: TokenConvNERHead,
    model_router: ModelRouter,
    device: torch.device,
    amp_dtype: torch.dtype,
    threshold: float,
    model_label: str,
    lambda_cost: float | None = None,
    has_router: bool = False,
    has_pii: bool = False,
    batch_size: int = 32,
    suite_target: str = "all",
    pii_validator: PIIValidator | None = None,
) -> None:
    """Dispatch separated dry-run suites ('1', '2', '3', or 'all')."""
    target = suite_target.strip().lower()
    if target in {"1", "all"}:
        run_head1_suite(
            normalizer,
            tokenizer,
            backbone,
            security_head,
            router_head,
            pii_head,
            device,
            amp_dtype,
            threshold,
            model_label,
            batch_size=batch_size,
        )
    if target in {"2", "all"}:
        run_head2_suite(
            normalizer,
            tokenizer,
            backbone,
            security_head,
            router_head,
            pii_head,
            model_router,
            device,
            amp_dtype,
            model_label,
            lambda_cost=lambda_cost,
            has_router=has_router,
            batch_size=batch_size,
        )
    if target in {"3", "all"}:
        run_head3_suite(
            normalizer,
            tokenizer,
            backbone,
            security_head,
            router_head,
            pii_head,
            device,
            amp_dtype,
            model_label,
            has_pii=has_pii,
            batch_size=batch_size,
            pii_validator=pii_validator,
        )


def print_checkpoints(ckpts: list[Path]) -> None:
    if not ckpts:
        print(f"[*] No .pt checkpoints found in {DEFAULT_CKPT_DIR}")
        return
    print(f"\nAvailable checkpoints ({len(ckpts)}):")
    for idx, path in enumerate(ckpts):
        size_mb = path.stat().st_size / (1024**2)
        print(f"  [{idx}] {path.relative_to(PROJECT_ROOT)} ({size_mb:.1f} MB)")


def print_models_registry(model_router: ModelRouter, active_lambda: float) -> None:
    print(
        f"\nEnabled Models in {model_router.config_path.name} (lambda_cost={active_lambda:.2f}):"
    )
    print(
        f"  {'Model ID':<32} {'Tier':<14} {'Blended$/1M':>11} {'NormCost':>8}  Capabilities [cre reas con dom ctx]"
    )
    for idx, mid in enumerate(model_router.model_ids):
        caps = " ".join(f"{v:.2f}" for v in model_router.capabilities[idx])
        print(
            f"  {mid:<32} {model_router.model_tiers[idx]:<14} "
            f"${model_router.blended_costs[idx]:>10.3f} {model_router.norm_costs[idx]:>8.3f}  [{caps}]"
        )


def _print_help() -> None:
    print(
        "\nCommands:\n"
        "  /1                 Run Head 1 Security suite (HEAD1_SUITE)\n"
        "  /2                 Run Head 2 Routing & ModelRouter suite (HEAD2_SUITE)\n"
        "  /3                 Run Head 3 PII NER suite (HEAD3_SUITE)\n"
        "  /suite             Run all three separated suites (/1 -> /2 -> /3)\n"
        "  /compare [1|2|3]   Compare base model + all checkpoints (optionally filter head)\n"
        "  /ckpts             List available checkpoints under checkpoints/\n"
        "  /load <idx|path>   Load a checkpoint by index (from /ckpts) or file path\n"
        "  /base              Reset to the base mmBERT model (untrained heads)\n"
        "  /threshold <val>   Set Unsafe probability threshold (default 0.50)\n"
        "  /lambda [val]      Get or override Pareto cost weight lambda_cost\n"
        "  /validate          Toggle deterministic PII validation (Luhn/IP/Phone/Email/Conf)\n"
        "  /strict_gov        Toggle strict Indian PAN regex & Aadhaar Verhoeff checksum\n"
        "  /tokens            Toggle per-token BIO debug output in single mode\n"
        "  /models            List enabled models from configs/models.yaml\n"
        "  /reload_models     Reload configs/models.yaml without restarting GPU model\n"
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
    parser = argparse.ArgumentParser(
        description="GlaDos dry-run & checkpoint benchmark suite."
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=None, help="Path to a .pt checkpoint"
    )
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
    parser.add_argument(
        "--suite",
        nargs="?",
        const="all",
        default=None,
        choices=["all", "1", "2", "3"],
        help="Run separated test suite and exit (default 'all', or specify 1/2/3)",
    )
    parser.add_argument(
        "--compare",
        nargs="?",
        const="all",
        default=None,
        choices=["all", "1", "2", "3"],
        help="Compare base + all checkpoints on suite and exit (default 'all', or 1/2/3)",
    )
    parser.add_argument(
        "--no-validate", action="store_true", help="Disable deterministic PII validator"
    )
    parser.add_argument(
        "--strict-gov-id",
        action="store_true",
        help="Enforce strict Indian PAN & Aadhaar Verhoeff validation",
    )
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
    print(
        f"[*] Loading PreTokenizerNormalizer, Tokenizer, ModelRouter, and {model_cfg['name']}..."
    )

    t_load = time.perf_counter()
    normalizer = PreTokenizerNormalizer()
    model_router = ModelRouter(config_path=args.models_config)
    pii_validator = PIIValidator.from_config()
    if args.no_validate:
        pii_validator.enabled = False
    if args.strict_gov_id:
        pii_validator.strict_gov_id = True
    lambda_cost: float | None = args.lambda_cost
    (
        backbone,
        security_head,
        router_head,
        pii_head,
        active_label,
        has_router,
        has_pii,
    ) = load_base_models(device, amp_dtype)
    tokenizer = AutoTokenizer.from_pretrained(backbone.model_name, use_fast=True)

    threshold_pinned = args.threshold is not None
    threshold = 0.5 if args.threshold is None else args.threshold

    if args.checkpoint is not None:
        ckpts = discover_checkpoints()
        ckpt_path = resolve_checkpoint_target(str(args.checkpoint), ckpts)
        active_label, ckpt_thresh, has_router, has_pii = apply_checkpoint(
            ckpt_path, backbone, security_head, router_head, pii_head, device, amp_dtype
        )
        if not threshold_pinned and ckpt_thresh is not None:
            threshold = ckpt_thresh

    warmup_models(
        tokenizer, backbone, security_head, router_head, pii_head, device, amp_dtype
    )
    print(
        f"[*] Stack ready in {time.perf_counter() - t_load:.2f}s (active: {active_label})"
    )

    if args.compare is not None:
        run_curated_suite(
            normalizer,
            tokenizer,
            backbone,
            security_head,
            router_head,
            pii_head,
            model_router,
            device,
            amp_dtype,
            threshold,
            "base (untrained heads)",
            lambda_cost=lambda_cost,
            has_router=False,
            has_pii=False,
            suite_target=args.compare,
            pii_validator=pii_validator,
        )
        for ckpt_path in discover_checkpoints():
            lbl, ckpt_thresh, ckpt_has_rt, ckpt_has_pii = apply_checkpoint(
                ckpt_path,
                backbone,
                security_head,
                router_head,
                pii_head,
                device,
                amp_dtype,
            )
            use_thresh = (
                threshold if threshold_pinned or ckpt_thresh is None else ckpt_thresh
            )
            run_curated_suite(
                normalizer,
                tokenizer,
                backbone,
                security_head,
                router_head,
                pii_head,
                model_router,
                device,
                amp_dtype,
                use_thresh,
                lbl,
                lambda_cost=lambda_cost,
                has_router=ckpt_has_rt,
                has_pii=ckpt_has_pii,
                suite_target=args.compare,
                pii_validator=pii_validator,
            )
        return

    if args.suite is not None:
        run_curated_suite(
            normalizer,
            tokenizer,
            backbone,
            security_head,
            router_head,
            pii_head,
            model_router,
            device,
            amp_dtype,
            threshold,
            active_label,
            lambda_cost=lambda_cost,
            has_router=has_router,
            has_pii=has_pii,
            suite_target=args.suite,
            pii_validator=pii_validator,
        )
        return

    mode = "single"
    show_pii_tokens = False
    prompt_buffer: list[str] = []
    print(
        "[*] Default mode: single. Type /help for /1 /2 /3 suites, checkpoint, router, pii, and batch commands."
    )

    while True:
        label = f"Buffer({len(prompt_buffer)})" if mode == "buffer" else "Single"
        try:
            raw = input(f"\n[{label}]> ").strip()
        except EOFError, KeyboardInterrupt:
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
            active_lam = (
                model_router.default_lambda_cost if lambda_cost is None else lambda_cost
            )
            print_models_registry(model_router, active_lam)
            continue
        if cmd == "/reload_models":
            model_router.reload()
            print(
                f"[*] Reloaded {model_router.config_path.name} ({len(model_router.model_ids)} enabled models, default lambda_cost={model_router.default_lambda_cost:.2f})"
            )
            continue
        if cmd == "/lambda":
            if len(cmd_parts) < 2:
                active_lam = (
                    model_router.default_lambda_cost
                    if lambda_cost is None
                    else lambda_cost
                )
                print(
                    f"[*] Current lambda_cost: {active_lam:.2f} (YAML default: {model_router.default_lambda_cost:.2f})"
                )
                continue
            try:
                lambda_cost = float(cmd_parts[1])
                print(f"[*] Overrode lambda_cost to {lambda_cost:.2f}")
            except ValueError:
                print("[!] Usage: /lambda <float> (e.g., /lambda 0.10)")
            continue
        if cmd == "/validate":
            pii_validator.enabled = not pii_validator.enabled
            print(
                f"[*] Deterministic PII validator: {'ON' if pii_validator.enabled else 'OFF (raw)'}"
            )
            continue
        if cmd == "/strict_gov":
            pii_validator.strict_gov_id = not pii_validator.strict_gov_id
            print(
                f"[*] Strict Gov-ID validation (PAN regex & Aadhaar Verhoeff): {'ON' if pii_validator.strict_gov_id else 'OFF'}"
            )
            continue
        if cmd == "/tokens":
            show_pii_tokens = not show_pii_tokens
            print(
                f"[*] Per-token BIO debug output: {'ON' if show_pii_tokens else 'OFF'}"
            )
            continue
        if cmd == "/base":
            del backbone, security_head, router_head, pii_head
            if device.type == "cuda":
                torch.cuda.empty_cache()
            (
                backbone,
                security_head,
                router_head,
                pii_head,
                active_label,
                has_router,
                has_pii,
            ) = load_base_models(device, amp_dtype)
            warmup_models(
                tokenizer,
                backbone,
                security_head,
                router_head,
                pii_head,
                device,
                amp_dtype,
            )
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
            active_label, ckpt_thresh, has_router, has_pii = apply_checkpoint(
                ckpt_path,
                backbone,
                security_head,
                router_head,
                pii_head,
                device,
                amp_dtype,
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
        if cmd in {"/1", "/2", "/3"}:
            run_curated_suite(
                normalizer,
                tokenizer,
                backbone,
                security_head,
                router_head,
                pii_head,
                model_router,
                device,
                amp_dtype,
                threshold,
                active_label,
                lambda_cost=lambda_cost,
                has_router=has_router,
                has_pii=has_pii,
                suite_target=cmd[1:],
                pii_validator=pii_validator,
            )
            continue
        if cmd == "/suite":
            target = cmd_parts[1].strip() if len(cmd_parts) > 1 else "all"
            if target not in {"all", "1", "2", "3"}:
                print("[!] Usage: /suite [1|2|3|all]")
                continue
            run_curated_suite(
                normalizer,
                tokenizer,
                backbone,
                security_head,
                router_head,
                pii_head,
                model_router,
                device,
                amp_dtype,
                threshold,
                active_label,
                lambda_cost=lambda_cost,
                has_router=has_router,
                has_pii=has_pii,
                suite_target=target,
                pii_validator=pii_validator,
            )
            continue
        if cmd == "/compare":
            compare_target = cmd_parts[1].strip() if len(cmd_parts) > 1 else "all"
            if compare_target not in {"all", "1", "2", "3"}:
                print("[!] Usage: /compare [1|2|3|all]")
                continue
            del backbone, security_head, router_head, pii_head
            if device.type == "cuda":
                torch.cuda.empty_cache()
            (
                backbone,
                security_head,
                router_head,
                pii_head,
                active_label,
                has_router,
                has_pii,
            ) = load_base_models(device, amp_dtype)
            warmup_models(
                tokenizer,
                backbone,
                security_head,
                router_head,
                pii_head,
                device,
                amp_dtype,
            )
            run_curated_suite(
                normalizer,
                tokenizer,
                backbone,
                security_head,
                router_head,
                pii_head,
                model_router,
                device,
                amp_dtype,
                threshold,
                active_label,
                lambda_cost=lambda_cost,
                has_router=False,
                has_pii=False,
                suite_target=compare_target,
                pii_validator=pii_validator,
            )
            for ckpt_path in discover_checkpoints():
                active_label, ckpt_thresh, has_router, has_pii = apply_checkpoint(
                    ckpt_path,
                    backbone,
                    security_head,
                    router_head,
                    pii_head,
                    device,
                    amp_dtype,
                )
                use_thresh = (
                    threshold
                    if threshold_pinned or ckpt_thresh is None
                    else ckpt_thresh
                )
                run_curated_suite(
                    normalizer,
                    tokenizer,
                    backbone,
                    security_head,
                    router_head,
                    pii_head,
                    model_router,
                    device,
                    amp_dtype,
                    use_thresh,
                    active_label,
                    lambda_cost=lambda_cost,
                    has_router=has_router,
                    has_pii=has_pii,
                    suite_target=compare_target,
                    pii_validator=pii_validator,
                )
            continue
        if cmd == "/buffer":
            mode = "buffer"
            print(
                f"[*] Switched to BUFFER mode ({len(prompt_buffer)} queued). Use /run to execute batch."
            )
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
                print(
                    "[*] Buffer is empty. Enter prompts in /buffer mode first (or use /bench <N>)."
                )
                continue
            run_batch(
                prompt_buffer,
                normalizer,
                tokenizer,
                backbone,
                security_head,
                router_head,
                pii_head,
                model_router,
                device,
                amp_dtype,
                threshold,
                lambda_cost=lambda_cost,
                model_label=active_label,
                has_router=has_router,
                has_pii=has_pii,
                show_pii_tokens=show_pii_tokens,
                pii_validator=pii_validator,
            )
            prompt_buffer.clear()
            continue
        if cmd == "/bench":
            if (
                len(cmd_parts) < 2
                or not cmd_parts[1].isdigit()
                or int(cmd_parts[1]) < 1
            ):
                print("[!] Usage: /bench <batch_size> (e.g., /bench 16)")
                continue
            target_n = int(cmd_parts[1])
            seed_prompts = (
                prompt_buffer
                if prompt_buffer
                else [row[2] for row in CURATED_SUITE[:4]]
            )
            bench_prompts = [
                seed_prompts[i % len(seed_prompts)] for i in range(target_n)
            ]
            run_batch(
                bench_prompts,
                normalizer,
                tokenizer,
                backbone,
                security_head,
                router_head,
                pii_head,
                model_router,
                device,
                amp_dtype,
                threshold,
                lambda_cost=lambda_cost,
                model_label=active_label,
                has_router=has_router,
                has_pii=has_pii,
                show_pii_tokens=show_pii_tokens,
                pii_validator=pii_validator,
            )
            continue

        if mode == "buffer":
            prompt_buffer.append(raw)
            print(
                f"[+] Buffered prompt #{len(prompt_buffer)} (total queued: {len(prompt_buffer)}). Run with /run."
            )
        else:
            run_batch(
                [raw],
                normalizer,
                tokenizer,
                backbone,
                security_head,
                router_head,
                pii_head,
                model_router,
                device,
                amp_dtype,
                threshold,
                lambda_cost=lambda_cost,
                model_label=active_label,
                has_router=has_router,
                has_pii=has_pii,
                show_pii_tokens=show_pii_tokens,
                pii_validator=pii_validator,
            )


if __name__ == "__main__":
    main()
