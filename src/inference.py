"""Unified GlaDos inference pipeline: PreTokenizerNormalizer -> mmBERT (3 heads) -> Router -> PII Validator."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import torch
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
        warmup: bool = True,
    ):
        self.config_path = (
            Path(config_path)
            if config_path is not None
            else (PROJECT_ROOT / "configs" / "config.yaml")
        )
        self.full_cfg = load_config(self.config_path)
        self.model_cfg = self.full_cfg["model"]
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

    def _forward_heads(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mix_layers = getattr(self.pii_head, "num_mix_layers", 1)
        use_hidden_mix = mix_layers > 1
        backbone_out = self.backbone(
            input_ids, attention_mask, output_hidden_states=use_hidden_mix
        )
        sec_logits = self.security_head(backbone_out["cls_embedding"])
        route_logits = self.router_head(backbone_out["cls_embedding"])
        ner_in = (
            backbone_out["hidden_states"][-mix_layers:]
            if use_hidden_mix
            else backbone_out["last_hidden_state"]
        )
        pii_logits = self.pii_head(ner_in, attention_mask)
        return sec_logits, route_logits, pii_logits

    def _warmup(self) -> None:
        toks = self.tokenizer("[USER] pipeline warmup", return_tensors="pt").to(
            self.device
        )
        with torch.inference_mode():
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.amp_enabled,
            ):
                for _ in range(2):
                    self._forward_heads(toks["input_ids"], toks["attention_mask"])
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def inspect_batch(
        self,
        prompts: Sequence[str],
        lambda_cost: float | None = None,
        security_threshold: float | None = None,
        validate_pii: bool | None = None,
        strict_gov_id: bool | None = None,
    ) -> list[InferenceResult]:
        """Run normalized shared-backbone inference, routing, and validated PII redaction for a batch."""
        if not prompts:
            return []

        thresh = (
            self.security_threshold
            if security_threshold is None
            else float(security_threshold)
        )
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

            encoded = self.tokenizer(
                normalized_list,
                padding=True,
                truncation=True,
                max_length=int(self.model_cfg.get("max_length", 512)),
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
            id2label = getattr(self.pii_head, "id2label", PII_IO_ID2LABEL)

            results: list[InferenceResult] = []
            norm_ms = (t1 - t0) * 1000
            tok_ms = (t2 - t1) * 1000
            fwd_ms = (t4 - t3) * 1000
            route_ms = (t5 - t4) * 1000

            t6 = time.perf_counter()
            for idx, (
                raw_prompt,
                norm_text,
                s_prob,
                r_vec,
                dec,
                offsets,
                mask,
                p_ids,
                p_probs,
            ) in enumerate(
                zip(
                    prompts,
                    normalized_list,
                    sec_probs,
                    route_scores,
                    decisions,
                    offset_mappings,
                    attn_masks,
                    pii_pred_ids,
                    pii_probs,
                )
            ):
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

                unsafe_p = float(s_prob[1])
                benign_p = float(s_prob[0])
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
                    )
                )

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
    ) -> InferenceResult:
        """Run unified inspection, routing, and validated PII redaction for a single prompt."""
        return self.inspect_batch(
            [prompt],
            lambda_cost=lambda_cost,
            security_threshold=security_threshold,
            validate_pii=validate_pii,
            strict_gov_id=strict_gov_id,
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
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    pipe = GlaDosPipeline(
        checkpoint_path=args.checkpoint,
        strict_gov_id=args.strict_gov_id,
        validate_pii=not args.no_validate,
    )
    res = pipe.inspect(args.prompt)
    print(f"Checkpoint : {pipe.checkpoint_name}")
    print(
        f"Security   : {res.security_label} (Unsafe={res.unsafe_prob:.4f}, thresh={res.security_threshold:.3f})"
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
