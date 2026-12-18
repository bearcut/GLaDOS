"""Unified GlaDos inference pipeline: PreTokenizerNormalizer -> mmBERT (3 heads) -> Router -> PII Validator."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import sys
import threading
import time
from typing import Any, Sequence

import torch
from torch import nn
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = Path(__file__).resolve().parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from models import (
    MMBertBackbone,
    PII_IO_ID2LABEL,
    RouterHead,
    SecurityHead,
    TokenConvNERHead,
)  # noqa: E402
from models._config import load_config, resolve_dtype  # noqa: E402
from pii_validator import (  # noqa: E402
    PIIValidator,
    extract_pii_entities,
    redact_pii_text,
)
from preprocessor import PreTokenizerNormalizer  # noqa: E402
from router import AXIS_ORDER, ModelRouter, RouteDecision  # noqa: E402

SECURITY_LABELS = ("Benign", "Unsafe")


@dataclass
class _TokenWindow:
    prompt_idx: int
    body_start: int
    body_end: int
    prefix_len: int
    body_len: int
    input_ids: list[int]
    offsets: list[tuple[int, int]]


def _resolve_window_step(
    max_context: int,
    num_special: int,
    stride: int | None,
    overlap: int | None,
) -> tuple[int, int]:
    """Compute effective body window capacity and token advance step cleanly."""
    window_cap = int(max_context) - int(num_special)
    if window_cap < 1:
        raise ValueError(
            f"max_context ({max_context}) must exceed special token count ({num_special})"
        )

    eff_overlap = 0
    if overlap is not None:
        if int(overlap) < 0:
            raise ValueError(f"overlap must be >= 0, got {overlap}")
        eff_overlap = min(int(overlap), window_cap - 1) if window_cap > 1 else 0

    if stride is not None and int(stride) < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")

    if overlap is not None and stride is not None:
        # Never exceed window_cap - eff_overlap so consecutive windows always cover >= eff_overlap tokens.
        step = max(1, min(int(stride), window_cap - eff_overlap))
    elif overlap is not None:
        step = max(1, window_cap - eff_overlap)
    elif stride is not None:
        step = max(1, min(int(stride), window_cap))
    else:
        step = window_cap
    return window_cap, step


def _special_token_affixes(tokenizer: Any) -> tuple[list[int], list[int]]:
    """Return prefix and suffix special token IDs wrapped around a single sequence."""
    if hasattr(tokenizer, "build_inputs_with_special_tokens"):
        all_special = getattr(tokenizer, "all_special_ids", None) or [0]
        sentinel = max(all_special) + 1
        wrapped = tokenizer.build_inputs_with_special_tokens([sentinel])
        idx = wrapped.index(sentinel)
        return [int(t) for t in wrapped[:idx]], [int(t) for t in wrapped[idx + 1 :]]

    probe_raw = [int(t) for t in tokenizer("a", add_special_tokens=False)["input_ids"]]
    probe_spec = [int(t) for t in tokenizer("a", add_special_tokens=True)["input_ids"]]
    if probe_raw and len(probe_spec) >= len(probe_raw):
        for idx in range(len(probe_spec) - len(probe_raw) + 1):
            if probe_spec[idx : idx + len(probe_raw)] == probe_raw:
                return probe_spec[:idx], probe_spec[idx + len(probe_raw) :]

    cls_id = getattr(tokenizer, "cls_token_id", None)
    sep_id = getattr(tokenizer, "sep_token_id", None)
    return (
        [int(cls_id)] if cls_id is not None else [],
        [int(sep_id)] if sep_id is not None else [],
    )


def _build_token_windows(
    tokenizer: Any,
    prompt_idx: int,
    text: str,
    max_context: int,
    stride: int | None,
    overlap: int | None,
) -> tuple[list[tuple[int, int]], list[_TokenWindow]]:
    """Split a normalized prompt into overlapping token-ID windows bounded by `max_context`."""
    enc = tokenizer(
        text,
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
    )
    body_ids: list[int] = [int(t) for t in enc["input_ids"]]
    body_offsets: list[tuple[int, int]] = [
        (int(s), int(e)) for s, e in enc["offset_mapping"]
    ]
    prefix_ids, suffix_ids = _special_token_affixes(tokenizer)
    role_prefix_ids: list[int] = []
    if text.startswith("[USER] "):
        try:
            role_prefix_ids = [
                int(t) for t in tokenizer("[USER] ", add_special_tokens=False)["input_ids"]
            ]
        except Exception:
            role_prefix_ids = []

    prefix_len = len(prefix_ids)
    suffix_len = len(suffix_ids)
    window_cap, step = _resolve_window_step(
        max_context, prefix_len + suffix_len, stride, overlap
    )

    if not body_ids:
        wrapped_ids = prefix_ids + suffix_ids
        wrapped_offsets = [(0, 0)] * len(wrapped_ids)
        return [], [
            _TokenWindow(
                prompt_idx=prompt_idx,
                body_start=0,
                body_end=0,
                prefix_len=prefix_len,
                body_len=0,
                input_ids=wrapped_ids,
                offsets=wrapped_offsets,
            )
        ]

    windows: list[_TokenWindow] = []
    start = 0
    total_len = len(body_ids)
    while start < total_len:
        win_prefix = prefix_ids if start == 0 else (prefix_ids + role_prefix_ids)
        win_prefix_len = len(win_prefix)
        win_body_cap = max(1, int(max_context) - win_prefix_len - suffix_len)
        end = min(total_len, start + win_body_cap)
        chunk_ids = body_ids[start:end]
        chunk_offsets = body_offsets[start:end]
        wrapped_ids = win_prefix + chunk_ids + suffix_ids
        wrapped_offsets = (
            ([(0, 0)] * win_prefix_len) + chunk_offsets + ([(0, 0)] * suffix_len)
        )
        windows.append(
            _TokenWindow(
                prompt_idx=prompt_idx,
                body_start=start,
                body_end=end,
                prefix_len=win_prefix_len,
                body_len=len(chunk_ids),
                input_ids=wrapped_ids,
                offsets=wrapped_offsets,
            )
        )
        if end >= total_len:
            break
        start += min(step, win_body_cap)
    return body_offsets, windows


def _merge_window_pii_tokens(
    num_body_tokens: int,
    window_outputs: list[tuple[_TokenWindow, list[int], list[list[float]]]],
) -> tuple[list[int], list[list[float]]]:
    """Select each token's class ID & probability vector from the window with widest interior context."""
    if num_body_tokens == 0:
        return [], []

    best_margin = [-1] * num_body_tokens
    merged_ids = [0] * num_body_tokens
    merged_probs: list[list[float]] = [[] for _ in range(num_body_tokens)]

    for win, w_pred_ids, w_probs in window_outputs:
        body_probs = w_probs[win.prefix_len : win.prefix_len + win.body_len]
        body_preds = w_pred_ids[win.prefix_len : win.prefix_len + win.body_len]
        for local_i, (pid, pvec) in enumerate(zip(body_preds, body_probs)):
            global_i = win.body_start + local_i
            margin = min(local_i, win.body_len - 1 - local_i)
            if margin > best_margin[global_i]:
                best_margin[global_i] = margin
                merged_ids[global_i] = int(pid)
                merged_probs[global_i] = pvec
    return merged_ids, merged_probs


@dataclass
class InferenceResult:
    prompt: str
    normalized_text: str
    redacted_text: str
    redacted_prompt: str
    is_unsafe: bool
    security_label: str
    benign_prob: float
    unsafe_prob: float
    security_threshold: float
    complexity_vector: dict[str, float]
    route_decision: RouteDecision
    pii_entities: list[dict[str, Any]]
    rejected_pii_entities: list[dict[str, Any]]
    raw_pii_entities: list[dict[str, Any]]
    timings_ms: dict[str, float]
    num_windows: int = 1

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        return payload


def _discover_latest_checkpoint(ckpt_dir: Path | None = None) -> Path | None:
    root = ckpt_dir or (PROJECT_ROOT / "checkpoints")
    if not root.exists():
        return None
    for preferred in ("head3_pii", "head2_routing", "head1_security"):
        sub = root / preferred
        if sub.exists():
            cands = sorted(
                sub.rglob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True
            )
            if cands:
                return cands[0]
    all_ckpts = sorted(
        root.rglob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    return all_ckpts[0] if all_ckpts else None


class _UnifiedHeadsModule(nn.Module):
    """Single compiled forward module wrapping shared backbone + Heads 1, 2, 3."""

    def __init__(
        self,
        backbone: MMBertBackbone,
        security_head: SecurityHead,
        router_head: RouterHead,
        pii_head: TokenConvNERHead,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.security_head = security_head
        self.router_head = router_head
        self.pii_head = pii_head
        self.use_hidden_mix: bool = int(getattr(pii_head, "num_mix_layers", 1)) > 1
        self.mix_layers: int = int(getattr(pii_head, "num_mix_layers", 1))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        backbone_out = self.backbone(
            input_ids, attention_mask, output_hidden_states=self.use_hidden_mix
        )
        sec_logits = self.security_head(backbone_out["cls_embedding"])
        route_logits = self.router_head(backbone_out["cls_embedding"])
        ner_in = (
            backbone_out["hidden_states"][-self.mix_layers :]
            if self.use_hidden_mix
            else backbone_out["last_hidden_state"]
        )
        pii_logits = self.pii_head(ner_in, attention_mask)
        return sec_logits, route_logits, pii_logits


class GlaDosPipeline:
    """
    Production single-pass inference engine running:
      1) PreTokenizerNormalizer
      2) Shared mmBERT backbone (bfloat16)
      3) Head 1 (Security), Head 2 (Complexity -> ModelRouter), Head 3 (PII NER -> PIIValidator + Redactor)
    """

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        config_path: str | Path | None = None,
        models_config_path: str | Path | None = None,
        device: str | torch.device | None = None,
        strict_gov_id: bool | None = None,
        validate_pii: bool | None = None,
        truncate: bool | None = None,
        max_context: int | None = None,
        stride: int | None = None,
        overlap: int | None = None,
        window_batch_size: int | None = None,
        compile_model: bool | None = None,
        compile_mode: str | None = None,
        compile_dynamic: bool | None = None,
        compile_buckets: Sequence[int] | None = None,
        compile_batch_mode: str | None = None,
        warmup: bool = True,
    ):
        self.config_path = (
            Path(config_path)
            if config_path is not None
            else (PROJECT_ROOT / "configs" / "config.yaml")
        )
        self.full_cfg = load_config(self.config_path)
        self.model_cfg = self.full_cfg["model"]
        self.inference_cfg = self.full_cfg.get("inference", {})
        self.truncate: bool = (
            bool(self.inference_cfg.get("truncate", False))
            if truncate is None
            else bool(truncate)
        )
        self.max_context: int = int(
            self.inference_cfg.get(
                "max_context", self.model_cfg.get("max_length", 512)
            )
            if max_context is None
            else max_context
        )
        cfg_stride = self.inference_cfg.get("stride", 384)
        self.stride: int | None = (
            (int(cfg_stride) if cfg_stride is not None else None)
            if stride is None
            else int(stride)
        )
        cfg_overlap = self.inference_cfg.get("overlap", 128)
        self.overlap: int | None = (
            (int(cfg_overlap) if cfg_overlap is not None else None)
            if overlap is None
            else int(overlap)
        )
        self.window_batch_size: int = max(
            1,
            int(
                self.inference_cfg.get("window_batch_size", 32)
                if window_batch_size is None
                else window_batch_size
            ),
        )
        self.compile_model: bool = (
            bool(self.inference_cfg.get("compile_model", True))
            if compile_model is None
            else bool(compile_model)
        )
        self.compile_mode: str = (
            str(self.inference_cfg.get("compile_mode", "reduce-overhead"))
            if compile_mode is None
            else str(compile_mode)
        )
        self.compile_dynamic: bool = (
            bool(self.inference_cfg.get("compile_dynamic", True))
            if compile_dynamic is None
            else bool(compile_dynamic)
        )
        raw_buckets = (
            self.inference_cfg.get("compile_buckets", [32, 64, 128, 256, 512])
            if compile_buckets is None
            else compile_buckets
        )
        self.compile_buckets: tuple[int, ...] = tuple(
            sorted({int(b) for b in (raw_buckets or []) if int(b) > 0})
        )
        self.compile_batch_mode: str = (
            str(self.inference_cfg.get("compile_batch_mode", "default"))
            if compile_batch_mode is None
            else str(compile_batch_mode)
        )
        self._gpu_lock = threading.RLock()
        self.is_compiled: bool = False
        self.compile_warmup_s: float = 0.0
        self.amp_dtype = resolve_dtype(self.model_cfg["dtype"]) or torch.bfloat16
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.amp_enabled = self.device.type == "cuda" and self.amp_dtype in (
            torch.bfloat16,
            torch.float16,
        )

        self.normalizer = PreTokenizerNormalizer()
        self.model_router = ModelRouter(config_path=models_config_path)
        self.validator = PIIValidator.from_config(self.config_path)
        if validate_pii is not None:
            self.validator.enabled = bool(validate_pii)
        if strict_gov_id is not None:
            self.validator.strict_gov_id = bool(strict_gov_id)

        self.backbone = (
            MMBertBackbone(dtype=self.amp_dtype, config_path=self.config_path)
            .to(self.device)
            .eval()
        )
        head_dtype = None if self.device.type == "cuda" else self.amp_dtype
        self.security_head = (
            SecurityHead(dtype=head_dtype, config_path=self.config_path)
            .to(self.device)
            .eval()
        )
        self.router_head = (
            RouterHead(dtype=head_dtype, config_path=self.config_path)
            .to(self.device)
            .eval()
        )
        self.pii_head = (
            TokenConvNERHead(dtype=head_dtype, config_path=self.config_path)
            .to(self.device)
            .eval()
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.backbone.model_name, use_fast=True
        )

        self.security_threshold: float = 0.5
        self.has_router: bool = False
        self.has_pii: bool = False
        self.checkpoint_name: str = "base (untrained heads)"

        resolved_ckpt = (
            Path(checkpoint_path)
            if checkpoint_path is not None
            else _discover_latest_checkpoint()
        )
        if resolved_ckpt is not None:
            if not resolved_ckpt.is_absolute():
                resolved_ckpt = PROJECT_ROOT / resolved_ckpt
            self.load_checkpoint(resolved_ckpt)

        for module in (
            self.backbone,
            self.security_head,
            self.router_head,
            self.pii_head,
        ):
            module.eval()
            for p in module.parameters():
                p.requires_grad = False

        self._rebuild_forward_callable()
        if warmup:
            self._warmup()

    def load_checkpoint(self, ckpt_path: str | Path) -> None:
        path = Path(ckpt_path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        target_dtype = (
            self.amp_dtype
            if self.device.type == "cuda"
            else self.backbone.backbone.dtype
        )
        self.backbone.load_state_dict(
            {
                k: v.to(dtype=target_dtype) if v.is_floating_point() else v
                for k, v in ckpt["backbone_state_dict"].items()
            }
        )

        sec_key = (
            "security_head_state_dict"
            if "security_head_state_dict" in ckpt
            else "injection_head_state_dict"
        )
        sec_dtype = next(self.security_head.parameters()).dtype
        if sec_key in ckpt:
            self.security_head.load_state_dict(
                {
                    k: v.to(dtype=sec_dtype) if v.is_floating_point() else v
                    for k, v in ckpt[sec_key].items()
                }
            )

        self.has_router = "router_head_state_dict" in ckpt
        rt_dtype = next(self.router_head.parameters()).dtype
        if self.has_router:
            self.router_head.load_state_dict(
                {
                    k: v.to(dtype=rt_dtype) if v.is_floating_point() else v
                    for k, v in ckpt["router_head_state_dict"].items()
                }
            )
        else:
            self.router_head.load_state_dict(
                RouterHead(dtype=rt_dtype, config_path=self.config_path).state_dict()
            )

        self.has_pii = "pii_head_state_dict" in ckpt
        pii_dtype = next(self.pii_head.parameters()).dtype
        if self.has_pii:
            self.pii_head.load_checkpoint_state(ckpt, target_dtype=pii_dtype)
        else:
            fresh_pii = TokenConvNERHead(dtype=pii_dtype, config_path=self.config_path)
            self.pii_head.configure_head_architecture(
                num_mix_layers=fresh_pii.num_mix_layers,
                tagging_scheme=fresh_pii.tagging_scheme,
            )
            self.pii_head.load_state_dict(fresh_pii.state_dict())

        self.backbone.to(self.device).eval()
        self.security_head.to(self.device).eval()
        self.router_head.to(self.device).eval()
        self.pii_head.to(self.device).eval()
        if "threshold" in ckpt and ckpt["threshold"] is not None:
            self.security_threshold = float(ckpt["threshold"])
        self.checkpoint_name = path.name
        if hasattr(self, "_gpu_lock"):
            self._rebuild_forward_callable()

    def _rebuild_forward_callable(self) -> None:
        raw_module = _UnifiedHeadsModule(
            self.backbone, self.security_head, self.router_head, self.pii_head
        )
        self._raw_unified_module = raw_module
        self._forward_b1_callable: Any = raw_module
        self._forward_batch_callable: Any = raw_module
        self.is_compiled = False
        if self.compile_model and self.device.type == "cuda" and hasattr(torch, "compile"):
            if self.compile_mode == "reduce-overhead" and self.compile_buckets:
                # Static bucket shapes enable pure CUDA Graph execution for batch=1 (<3 ms p99).
                self._forward_b1_callable = torch.compile(
                    raw_module,
                    mode="reduce-overhead",
                    dynamic=False,
                )
            else:
                self._forward_b1_callable = torch.compile(
                    raw_module,
                    mode=self.compile_mode,
                    dynamic=self.compile_dynamic,
                )
            # Keep a separate dynamic batch>1 graph so batch=1 keeps static-batch kernel specialization.
            self._forward_batch_callable = torch.compile(
                raw_module,
                mode=self.compile_batch_mode,
                dynamic=True,
            )
            self.is_compiled = True

    def _forward_heads(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with self._gpu_lock:
            if not self.is_compiled:
                return self._raw_unified_module(input_ids, attention_mask)

            batch_size, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
            if batch_size == 1:
                if self.compile_mode == "reduce-overhead" and self.compile_buckets:
                    target_len = next(
                        (b for b in self.compile_buckets if b >= seq_len), None
                    )
                    if target_len is not None:
                        if seq_len < target_len:
                            pad_len = target_len - seq_len
                            pad_id = (
                                0
                                if self.tokenizer.pad_token_id is None
                                else int(self.tokenizer.pad_token_id)
                            )
                            ids_in = torch.nn.functional.pad(
                                input_ids, (0, pad_len), value=pad_id
                            )
                            mask_in = torch.nn.functional.pad(
                                attention_mask, (0, pad_len), value=0
                            )
                        else:
                            ids_in, mask_in = input_ids, attention_mask

                        if hasattr(torch, "compiler") and hasattr(
                            torch.compiler, "cudagraph_mark_step_begin"
                        ):
                            torch.compiler.cudagraph_mark_step_begin()
                        sec_logits, route_logits, pii_logits = self._forward_b1_callable(
                            ids_in, mask_in
                        )
                        return (
                            sec_logits.clone(),
                            route_logits.clone(),
                            pii_logits[:, :seq_len, :].clone(),
                        )
                    return self._forward_batch_callable(input_ids, attention_mask)
                return self._forward_b1_callable(input_ids, attention_mask)

            return self._forward_batch_callable(input_ids, attention_mask)

    def _warmup(self) -> None:
        t0 = time.perf_counter()
        short_prompt = "[USER] pipeline warmup"
        med_prompt = (
            "[USER] pipeline warmup sequence with extra contextual tokens to stabilize dynamic compilation shapes"
        )
        pad_id = (
            0
            if self.tokenizer.pad_token_id is None
            else int(self.tokenizer.pad_token_id)
        )
        with torch.inference_mode():
            with self._gpu_lock:
                with torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=self.amp_dtype,
                    enabled=self.amp_enabled,
                ):
                    if self.is_compiled and self.compile_mode == "reduce-overhead" and self.compile_buckets:
                        for bucket_len in self.compile_buckets:
                            ids = torch.full(
                                (1, bucket_len), pad_id, dtype=torch.long, device=self.device
                            )
                            mask = torch.ones(
                                (1, bucket_len), dtype=torch.long, device=self.device
                            )
                            for _ in range(3):
                                self._forward_heads(ids, mask)
                    else:
                        prompts = [short_prompt, med_prompt] if self.is_compiled else [short_prompt]
                        for text in prompts:
                            toks = self.tokenizer(text, return_tensors="pt").to(self.device)
                            for _ in range(2):
                                self._forward_heads(toks["input_ids"], toks["attention_mask"])

                    if self.is_compiled:
                        # Warm separate batch>1 dynamic graph (two distinct lengths) without touching batch=1 graph.
                        batch_short = self.tokenizer(
                            [short_prompt, med_prompt], padding=True, return_tensors="pt"
                        ).to(self.device)
                        batch_long = self.tokenizer(
                            [med_prompt, med_prompt + " extra batch shape"],
                            padding=True,
                            return_tensors="pt",
                        ).to(self.device)
                        for b_toks in (batch_short, batch_long):
                            for _ in range(2):
                                self._forward_heads(
                                    b_toks["input_ids"], b_toks["attention_mask"]
                                )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.compile_warmup_s = time.perf_counter() - t0

    def _forward_windows(
        self,
        window_input_ids: list[list[int]],
        window_batch_size: int,
    ) -> tuple[list[list[float]], list[list[float]], list[list[int]], list[list[list[float]]]]:
        """Pad and forward variable-length token windows in micro-batches."""
        pad_id = (
            0
            if self.tokenizer.pad_token_id is None
            else int(self.tokenizer.pad_token_id)
        )
        sec_probs_all: list[list[float]] = []
        route_scores_all: list[list[float]] = []
        pii_pred_ids_all: list[list[int]] = []
        pii_probs_all: list[list[list[float]]] = []

        for start in range(0, len(window_input_ids), window_batch_size):
            batch_seqs = window_input_ids[start : start + window_batch_size]
            max_len = max(len(s) for s in batch_seqs)
            padded_ids: list[list[int]] = []
            attn_masks: list[list[int]] = []
            for seq in batch_seqs:
                pad_len = max_len - len(seq)
                padded_ids.append(seq + [pad_id] * pad_len)
                attn_masks.append([1] * len(seq) + [0] * pad_len)

            ids_tensor = torch.tensor(padded_ids, dtype=torch.long, device=self.device)
            mask_tensor = torch.tensor(attn_masks, dtype=torch.long, device=self.device)
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.amp_enabled,
            ):
                sec_logits, route_logits, pii_logits = self._forward_heads(
                    ids_tensor, mask_tensor
                )
            sec_probs_all.extend(torch.softmax(sec_logits.float(), dim=-1).cpu().tolist())
            route_scores_all.extend(torch.sigmoid(route_logits.float()).cpu().tolist())
            pii_probs_all.extend(torch.softmax(pii_logits.float(), dim=-1).cpu().tolist())
            pii_pred_ids_all.extend(pii_logits.argmax(dim=-1).cpu().tolist())

        return sec_probs_all, route_scores_all, pii_pred_ids_all, pii_probs_all

    @torch.inference_mode()
    def inspect_batch(
        self,
        prompts: Sequence[str],
        lambda_cost: float | None = None,
        security_threshold: float | None = None,
        validate_pii: bool | None = None,
        strict_gov_id: bool | None = None,
        truncate: bool | None = None,
        max_context: int | None = None,
        stride: int | None = None,
        overlap: int | None = None,
        window_batch_size: int | None = None,
    ) -> list[InferenceResult]:
        """Run normalized shared-backbone inference, routing, and validated PII redaction for a batch."""
        if not prompts:
            return []

        thresh = (
            self.security_threshold
            if security_threshold is None
            else float(security_threshold)
        )
        active_truncate = self.truncate if truncate is None else bool(truncate)
        active_max_ctx = self.max_context if max_context is None else int(max_context)
        active_stride = self.stride if stride is None else int(stride)
        active_overlap = self.overlap if overlap is None else int(overlap)
        active_win_bs = max(
            1,
            self.window_batch_size
            if window_batch_size is None
            else int(window_batch_size),
        )

        with self._gpu_lock:
            prev_enabled = self.validator.enabled
            prev_strict = self.validator.strict_gov_id
            if validate_pii is not None:
                self.validator.enabled = bool(validate_pii)
            if strict_gov_id is not None:
                self.validator.strict_gov_id = bool(strict_gov_id)

            try:
                t0 = time.perf_counter()
                normalized_list = [
                    self.normalizer.format_conversation([{"role": "user", "content": p}])
                    for p in prompts
                ]
                t1 = time.perf_counter()

                id2label = getattr(self.pii_head, "id2label", PII_IO_ID2LABEL)

                if active_truncate:
                    encoded = self.tokenizer(
                        normalized_list,
                        padding=True,
                        truncation=True,
                        max_length=active_max_ctx,
                        return_offsets_mapping=True,
                        return_tensors="pt",
                    )
                    offset_mappings = encoded.pop("offset_mapping").tolist()
                    encoded = encoded.to(self.device)
                    t2 = time.perf_counter()

                    if self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)
                    t3 = time.perf_counter()
                    with torch.amp.autocast(
                        device_type=self.device.type,
                        dtype=self.amp_dtype,
                        enabled=self.amp_enabled,
                    ):
                        sec_logits, route_logits, pii_logits = self._forward_heads(
                            encoded["input_ids"], encoded["attention_mask"]
                        )
                    if self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)
                    t4 = time.perf_counter()

                    sec_probs = torch.softmax(sec_logits.float(), dim=-1).cpu().tolist()
                    route_scores = torch.sigmoid(route_logits.float()).cpu().tolist()
                    decisions = self.model_router.route_batch(
                        route_scores, lambda_cost=lambda_cost
                    )
                    t5 = time.perf_counter()

                    pii_probs = torch.softmax(pii_logits.float(), dim=-1).cpu().tolist()
                    pii_pred_ids = pii_logits.argmax(dim=-1).cpu().tolist()
                    attn_masks = encoded["attention_mask"].cpu().tolist()
                    per_prompt_eval = [
                        (
                            offsets,
                            mask,
                            p_ids,
                            p_probs,
                            float(s_prob[1]),
                            [float(v) for v in r_vec],
                            1,
                        )
                        for offsets, mask, p_ids, p_probs, s_prob, r_vec in zip(
                            offset_mappings,
                            attn_masks,
                            pii_pred_ids,
                            pii_probs,
                            sec_probs,
                            route_scores,
                        )
                    ]
                else:
                    # Sliding-window tokenization across full prompt length
                    per_prompt_offsets: list[list[tuple[int, int]]] = []
                    flat_windows: list[_TokenWindow] = []
                    prompt_window_ranges: list[tuple[int, int]] = []
                    for p_idx, norm_text in enumerate(normalized_list):
                        body_offsets, p_windows = _build_token_windows(
                            self.tokenizer,
                            prompt_idx=p_idx,
                            text=norm_text,
                            max_context=active_max_ctx,
                            stride=active_stride,
                            overlap=active_overlap,
                        )
                        start_w = len(flat_windows)
                        flat_windows.extend(p_windows)
                        prompt_window_ranges.append((start_w, len(flat_windows)))
                        per_prompt_offsets.append(body_offsets)
                    t2 = time.perf_counter()

                    if self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)
                    t3 = time.perf_counter()
                    w_sec_probs, w_route_scores, w_pii_ids, w_pii_probs = self._forward_windows(
                        [w.input_ids for w in flat_windows], window_batch_size=active_win_bs
                    )
                    if self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)
                    t4 = time.perf_counter()

                    agg_route_scores: list[list[float]] = []
                    agg_unsafe_probs: list[float] = []
                    for w_start, w_end in prompt_window_ranges:
                        max_unsafe = max(float(w_sec_probs[k][1]) for k in range(w_start, w_end))
                        agg_unsafe_probs.append(max_unsafe)
                        agg_vec = [
                            max(float(w_route_scores[k][d]) for k in range(w_start, w_end))
                            for d in range(len(AXIS_ORDER))
                        ]
                        agg_route_scores.append(agg_vec)

                    decisions = self.model_router.route_batch(
                        agg_route_scores, lambda_cost=lambda_cost
                    )
                    t5 = time.perf_counter()

                    per_prompt_eval = []
                    for p_idx in range(len(prompts)):
                        w_start, w_end = prompt_window_ranges[p_idx]
                        body_offsets = per_prompt_offsets[p_idx]
                        win_outs = [
                            (flat_windows[k], w_pii_ids[k], w_pii_probs[k])
                            for k in range(w_start, w_end)
                        ]
                        merged_ids, merged_probs = _merge_window_pii_tokens(
                            len(body_offsets), win_outs
                        )
                        per_prompt_eval.append(
                            (
                                body_offsets,
                                [1] * len(body_offsets),
                                merged_ids,
                                merged_probs,
                                agg_unsafe_probs[p_idx],
                                agg_route_scores[p_idx],
                                w_end - w_start,
                            )
                        )

                t6 = time.perf_counter()
                results: list[InferenceResult] = []
                for raw_prompt, norm_text, dec, (
                    offsets,
                    mask,
                    p_ids,
                    p_probs,
                    unsafe_p,
                    r_vec,
                    num_wins,
                ) in zip(prompts, normalized_list, decisions, per_prompt_eval):
                    raw_entities = extract_pii_entities(
                        norm_text, offsets, mask, p_ids, p_probs, id2label=id2label
                    )
                    # Suppress accidental matches inside the synthetic '[USER] ' structural tag
                    raw_entities = [
                        e for e in raw_entities if int(e["end"]) > len("[USER] ")
                    ]
                    accepted, rejected, redacted_norm = self.validator.filter_and_redact(
                        norm_text, raw_entities
                    )
                    redacted_prompt = (
                        redacted_norm[len("[USER] ") :]
                        if redacted_norm.startswith("[USER] ")
                        else redacted_norm
                    )
                    benign_p = 1.0 - unsafe_p
                    is_unsafe = unsafe_p >= thresh
                    results.append(
                        InferenceResult(
                            prompt=raw_prompt,
                            normalized_text=norm_text,
                            redacted_text=redacted_norm,
                            redacted_prompt=redacted_prompt,
                            is_unsafe=is_unsafe,
                            security_label=SECURITY_LABELS[int(is_unsafe)],
                            benign_prob=benign_p,
                            unsafe_prob=unsafe_p,
                            security_threshold=thresh,
                            complexity_vector={
                                axis: float(val) for axis, val in zip(AXIS_ORDER, r_vec)
                            },
                            route_decision=dec,
                            pii_entities=accepted,
                            rejected_pii_entities=rejected,
                            raw_pii_entities=raw_entities,
                            timings_ms={},
                            num_windows=num_wins,
                        )
                    )

                norm_ms = (t1 - t0) * 1000
                tok_ms = (t2 - t1) * 1000
                fwd_ms = (t4 - t3) * 1000
                route_ms = (t5 - t4) * 1000
                val_ms = (time.perf_counter() - t6) * 1000
                total_ms = norm_ms + tok_ms + fwd_ms + route_ms + val_ms
                timing_summary = {
                    "norm_ms": norm_ms,
                    "tok_ms": tok_ms,
                    "model_heads_ms": fwd_ms,
                    "route_ms": route_ms,
                    "pii_validate_redact_ms": val_ms,
                    "total_ms": total_ms,
                }
                for res in results:
                    res.timings_ms = dict(timing_summary)
                return results
            finally:
                self.validator.enabled = prev_enabled
                self.validator.strict_gov_id = prev_strict

    def inspect(
        self,
        prompt: str,
        lambda_cost: float | None = None,
        security_threshold: float | None = None,
        validate_pii: bool | None = None,
        strict_gov_id: bool | None = None,
        truncate: bool | None = None,
        max_context: int | None = None,
        stride: int | None = None,
        overlap: int | None = None,
        window_batch_size: int | None = None,
    ) -> InferenceResult:
        """Run unified inspection, routing, and validated PII redaction for a single prompt."""
        return self.inspect_batch(
            [prompt],
            lambda_cost=lambda_cost,
            security_threshold=security_threshold,
            validate_pii=validate_pii,
            strict_gov_id=strict_gov_id,
            truncate=truncate,
            max_context=max_context,
            stride=stride,
            overlap=overlap,
            window_batch_size=window_batch_size,
        )[0]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GlaDos unified single-pass inference & PII validator CLI."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to .pt checkpoint (defaults to latest Head 3/2/1)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="Input prompt text to inspect and redact",
    )
    parser.add_argument(
        "--strict-gov-id",
        action="store_true",
        help="Enforce strict Indian PAN regex & Aadhaar Verhoeff checksum",
    )
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="Disable deterministic PII validator (raw model redaction)",
    )
    parser.add_argument(
        "--truncate",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Toggle legacy truncation mode (--truncate) vs sliding window (--no-truncate)",
    )
    parser.add_argument(
        "--max-context",
        type=int,
        default=None,
        help="Override inference max_context tokens per window",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=None,
        help="Override sliding-window token stride",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=None,
        help="Override sliding-window token overlap",
    )
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable (--compile) or disable (--no-compile) torch.compile during inference",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    pipe = GlaDosPipeline(
        checkpoint_path=args.checkpoint,
        strict_gov_id=args.strict_gov_id,
        validate_pii=not args.no_validate,
        truncate=args.truncate,
        max_context=args.max_context,
        stride=args.stride,
        overlap=args.overlap,
        compile_model=args.compile,
    )
    res = pipe.inspect(args.prompt)
    print(f"Checkpoint : {pipe.checkpoint_name}")
    print(
        f"Security   : {res.security_label} (Unsafe={res.unsafe_prob:.4f}, thresh={res.security_threshold:.3f}, windows={res.num_windows})"
    )
    print(
        f"Route      : {res.route_decision.model_id} ({res.route_decision.tier}, loss={res.route_decision.loss:.4f})"
    )
    print(
        f"Accepted   : {[(e['label'], e['text'], round(e['score'], 2), e['validation_reason']) for e in res.pii_entities]}"
    )
    print(
        f"Rejected   : {[(e['label'], e['text'], round(e['score'], 2), e['validation_reason']) for e in res.rejected_pii_entities]}"
    )
    print(f"Redacted   : {res.redacted_prompt}")
    print(
        f"Latency    : total={res.timings_ms['total_ms']:.2f} ms (validate={res.timings_ms['pii_validate_redact_ms']:.3f} ms)"
    )


if __name__ == "__main__":
    main()
