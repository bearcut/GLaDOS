"""Shared mmBERT encoder backbone library for GlaDos."""

from pathlib import Path

import torch
from torch import nn
from transformers import AutoConfig, AutoModel

from models._config import load_model_config, resolve_dtype


class MMBertBackbone(nn.Module):
    """Non-autoregressive mmBERT encoder wrapper exposing shared hidden states."""

    def __init__(
        self,
        model_name: str | None = None,
        attn_impl: str | None = None,
        dtype: str | torch.dtype | None = None,
        unfreeze_top_k_layers: int | None = None,
        config_path: str | Path | None = None,
    ):
        super().__init__()
        model_cfg = load_model_config(config_path)

        resolved_name = model_cfg["name"] if model_name is None else model_name
        resolved_attn = (
            model_cfg["attn_implementation"] if attn_impl is None else attn_impl
        )
        resolved_dtype = resolve_dtype(model_cfg["dtype"] if dtype is None else dtype)
        resolved_top_k = (
            model_cfg["unfreeze_top_k_layers"]
            if unfreeze_top_k_layers is None
            else unfreeze_top_k_layers
        )

        self.model_name: str = resolved_name
        self.unfreeze_top_k_layers: int = resolved_top_k

        self.config = AutoConfig.from_pretrained(resolved_name)
        self.backbone = AutoModel.from_pretrained(
            resolved_name,
            config=self.config,
            attn_implementation=resolved_attn,
            dtype=resolved_dtype,
        )
        self.hidden_size: int = self.config.hidden_size

    def set_training_phase(
        self,
        phase: int = 1,
        unfreeze_top_k_layers: int | None = None,
    ) -> None:
        """
        Configure backbone parameter freezing for two-phase fine-tuning.

        Phase 1: Freeze entire backbone (warmup classification heads only).
        Phase 2: Unfreeze the top K transformer layers + final norm.
        """
        if phase not in (1, 2):
            raise ValueError(f"Expected phase 1 or 2, got {phase}")

        for param in self.backbone.parameters():
            param.requires_grad = False

        if phase == 2:
            top_k = (
                self.unfreeze_top_k_layers
                if unfreeze_top_k_layers is None
                else unfreeze_top_k_layers
            )
            if top_k < 0:
                raise ValueError(f"Expected non-negative top_k, got {top_k}")
            if top_k > 0:
                for layer in self.backbone.layers[-top_k:]:
                    for param in layer.parameters():
                        param.requires_grad = True
            if hasattr(self.backbone, "final_norm"):
                for param in self.backbone.final_norm.parameters():
                    param.requires_grad = True

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        output_hidden_states: bool = False,
    ) -> dict[str, torch.Tensor | tuple[torch.Tensor, ...]]:
        """Run a single shared forward pass and return token, [CLS], and optional layer hidden states."""
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=output_hidden_states,
        )
        last_hidden_state = outputs.last_hidden_state  # [Batch, Seq_Len, hidden_size]
        cls_embedding = last_hidden_state[:, 0, :]  # [Batch, hidden_size]

        out: dict[str, torch.Tensor | tuple[torch.Tensor, ...]] = {
            "last_hidden_state": last_hidden_state,
            "cls_embedding": cls_embedding,
        }
        if output_hidden_states and outputs.hidden_states is not None:
            out["hidden_states"] = outputs.hidden_states
        return out
