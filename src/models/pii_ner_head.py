"""Head 3: Token-level PII & secrets NER head (23 BIO classes)."""

from pathlib import Path
from typing import Sequence

import torch
from torch import nn

from models._config import load_model_config, resolve_dtype

PII_ENTITY_TYPES: tuple[str, ...] = (
    "API_KEY",
    "EMAIL",
    "PHONE",
    "PERSON",
    "CREDIT_CARD",
    "GOV_ID",
    "ADDRESS",
    "FINANCIAL_ID",
    "IP_ADDRESS",
    "DOB",
    "PASSWORD",
)


def build_bio_labels(entity_types: Sequence[str] = PII_ENTITY_TYPES) -> tuple[str, ...]:
    """Build deterministic BIO tag tuple: O followed by B-<TYPE>, I-<TYPE> per entity."""
    labels: list[str] = ["O"]
    for ent in entity_types:
        labels.append(f"B-{ent}")
        labels.append(f"I-{ent}")
    return tuple(labels)


PII_BIO_LABELS: tuple[str, ...] = build_bio_labels(PII_ENTITY_TYPES)
PII_LABEL2ID: dict[str, int] = {lbl: idx for idx, lbl in enumerate(PII_BIO_LABELS)}
PII_ID2LABEL: dict[int, str] = {idx: lbl for idx, lbl in enumerate(PII_BIO_LABELS)}


class TokenConvNERHead(nn.Module):
    """
    Lightweight 1D-convolution token classification head over last_hidden_state.

    Architecture:
      LayerNorm(768) -> Dropout(0.1) -> mask padding tokens ->
      Conv1d(768, 256, kernel_size=3, padding=1) -> GELU -> Dropout(0.1) ->
      Linear(256, 23) outputting raw BIO logits [B, L, 23].
    """

    def __init__(
        self,
        hidden_size: int | None = None,
        conv_channels: int | None = None,
        num_classes: int | None = None,
        kernel_size: int | None = None,
        dropout: float | None = None,
        entity_types: Sequence[str] | None = None,
        dtype: str | torch.dtype | None = None,
        config_path: str | Path | None = None,
    ):
        super().__init__()
        model_cfg = load_model_config(config_path)
        heads_cfg = model_cfg["heads"]

        resolved_hidden = int(model_cfg["hidden_size"] if hidden_size is None else hidden_size)
        resolved_channels = int(
            heads_cfg.get("pii_bottleneck_size", 256) if conv_channels is None else conv_channels
        )
        resolved_entities = tuple(
            heads_cfg.get("pii_entities", PII_ENTITY_TYPES)
            if entity_types is None
            else entity_types
        )
        resolved_bio_labels = build_bio_labels(resolved_entities)
        resolved_classes = int(
            heads_cfg.get("num_pii_classes", len(resolved_bio_labels))
            if num_classes is None
            else num_classes
        )
        if resolved_classes != len(resolved_bio_labels):
            raise ValueError(
                f"num_classes ({resolved_classes}) does not match BIO schema size "
                f"({len(resolved_bio_labels)}) for entities {resolved_entities}"
            )
        resolved_kernel = int(heads_cfg.get("pii_kernel_size", 3) if kernel_size is None else kernel_size)
        resolved_dropout = float(model_cfg["dropout"] if dropout is None else dropout)
        resolved_dtype = resolve_dtype(dtype)

        self.entity_types: tuple[str, ...] = resolved_entities
        self.bio_labels: tuple[str, ...] = resolved_bio_labels
        self.label2id: dict[str, int] = {lbl: idx for idx, lbl in enumerate(resolved_bio_labels)}
        self.id2label: dict[int, str] = {idx: lbl for idx, lbl in enumerate(resolved_bio_labels)}
        self.num_classes: int = resolved_classes

        self.input_norm = nn.LayerNorm(resolved_hidden)
        self.input_dropout = nn.Dropout(resolved_dropout)
        self.conv = nn.Conv1d(
            in_channels=resolved_hidden,
            out_channels=resolved_channels,
            kernel_size=resolved_kernel,
            padding=resolved_kernel // 2,
        )
        self.act = nn.GELU()
        self.conv_dropout = nn.Dropout(resolved_dropout)
        self.classifier = nn.Linear(resolved_channels, resolved_classes)

        if resolved_dtype is not None:
            self.to(dtype=resolved_dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute token-level BIO logits [Batch, Seq_Len, Num_Classes]."""
        if hidden_states.ndim != 3:
            raise ValueError(
                f"Expected 3D [Batch, Seq_Len, Hidden] tensor, got shape {tuple(hidden_states.shape)}"
            )

        x = self.input_norm(hidden_states)
        x = self.input_dropout(x)
        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1).to(dtype=x.dtype)

        # Conv1d operates over [Batch, Channels, Seq_Len]
        x = self.conv(x.transpose(1, 2))
        x = self.act(x).transpose(1, 2)
        x = self.conv_dropout(x)
        return self.classifier(x)


PIINERHead = TokenConvNERHead
