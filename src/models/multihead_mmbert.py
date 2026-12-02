"""Shared mmBERT encoder backbone library for GlaDos."""

import torch
from torch import nn
from transformers import AutoConfig, AutoModel


class MMBertBackbone(nn.Module):
    """Non-autoregressive mmBERT encoder wrapper exposing shared hidden states."""

    def __init__(
        self,
        model_name: str = "jhu-clsp/mmbert-base",
        attn_impl: str = "sdpa",
        dtype: torch.dtype = torch.bfloat16,
        unfreeze_top_k_layers: int = 4,
    ):
        super().__init__()
        self.model_name = model_name
        self.unfreeze_top_k_layers = unfreeze_top_k_layers

        self.config = AutoConfig.from_pretrained(model_name)
        self.backbone = AutoModel.from_pretrained(
            model_name,
            config=self.config,
            attn_implementation=attn_impl,
            dtype=dtype,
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
    ) -> dict[str, torch.Tensor]:
        """Run a single shared forward pass and return token and [CLS] embeddings."""
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs.last_hidden_state  # [Batch, Seq_Len, hidden_size]
        cls_embedding = last_hidden_state[:, 0, :]     # [Batch, hidden_size]

        return {
            "last_hidden_state": last_hidden_state,
            "cls_embedding": cls_embedding,
        }
