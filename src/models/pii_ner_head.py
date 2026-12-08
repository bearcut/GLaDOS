"""Head 3: Token-level PII & secrets NER head (23 BIO classes) with learnable ScalarMix."""

from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F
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


class ScalarMix(nn.Module):
    """
    Learnable ELMo-style scalar mixture over the last K transformer hidden states:
      output = gamma * sum_{k=1..K} softmax(weights)[k] * LayerNorm(h_k)

    Per-layer parameter-free LayerNorm equalizes scale between pre-final_norm layers
    and the post-final_norm final layer of mmBERT before combining them.
    """

    def __init__(self, num_layers: int = 7, do_layer_norm: bool = True):
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"Expected num_layers >= 1, got {num_layers}")
        self.num_layers = int(num_layers)
        self.do_layer_norm = bool(do_layer_norm)
        self.weights = nn.Parameter(torch.zeros(self.num_layers))
        self.gamma = nn.Parameter(torch.ones(1))

    def get_normalized_weights(self) -> list[float]:
        with torch.no_grad():
            return torch.softmax(self.weights.float(), dim=0).cpu().tolist()

    def forward(self, hidden_states: Sequence[torch.Tensor] | torch.Tensor) -> torch.Tensor:
        if isinstance(hidden_states, torch.Tensor):
            if hidden_states.ndim == 3:
                if self.num_layers != 1:
                    raise ValueError(
                        f"ScalarMix(num_layers={self.num_layers}) requires {self.num_layers} layers, "
                        f"got a single 3D tensor {tuple(hidden_states.shape)}"
                    )
                layers = [hidden_states]
            elif hidden_states.ndim == 4:
                if hidden_states.shape[0] < self.num_layers:
                    raise ValueError(
                        f"Expected at least {self.num_layers} layers along dim 0, got {hidden_states.shape[0]}"
                    )
                layers = list(hidden_states[-self.num_layers :])
            else:
                raise ValueError(f"Expected 3D or 4D tensor in ScalarMix, got shape {tuple(hidden_states.shape)}")
        else:
            if len(hidden_states) < self.num_layers:
                raise ValueError(
                    f"Expected at least {self.num_layers} hidden state tensors, got {len(hidden_states)}"
                )
            layers = list(hidden_states[-self.num_layers :])

        norm_weights = torch.softmax(self.weights.float(), dim=0)
        normed = [
            F.layer_norm(h.float(), (h.shape[-1],)) if self.do_layer_norm else h.float()
            for h in layers
        ]
        stacked = torch.stack(normed, dim=0)  # [K, B, L, D]
        return self.gamma.float() * torch.sum(norm_weights.view(-1, 1, 1, 1) * stacked, dim=0)


class TokenConvNERHead(nn.Module):
    """
    Lightweight 1D-convolution token classification head with optional ScalarMix over
    the last K transformer layers.

    Architecture:
      (ScalarMix(K=7) if num_mix_layers > 1 else single hidden_state) ->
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
        num_mix_layers: int | None = None,
        scalar_mix_layer_norm: bool | None = None,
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
        resolved_mix_layers = int(
            heads_cfg.get("pii_scalar_mix_layers", 7) if num_mix_layers is None else num_mix_layers
        )
        resolved_mix_ln = bool(
            heads_cfg.get("pii_scalar_mix_layer_norm", True)
            if scalar_mix_layer_norm is None
            else scalar_mix_layer_norm
        )
        resolved_dtype = resolve_dtype(dtype)

        self.entity_types: tuple[str, ...] = resolved_entities
        self.bio_labels: tuple[str, ...] = resolved_bio_labels
        self.label2id: dict[str, int] = {lbl: idx for idx, lbl in enumerate(resolved_bio_labels)}
        self.id2label: dict[int, str] = {idx: lbl for idx, lbl in enumerate(resolved_bio_labels)}
        self.num_classes: int = resolved_classes
        self.num_mix_layers: int = max(1, resolved_mix_layers)

        self.scalar_mix: ScalarMix | None = (
            ScalarMix(num_layers=self.num_mix_layers, do_layer_norm=resolved_mix_ln)
            if self.num_mix_layers > 1
            else None
        )
        self.input_norm = nn.LayerNorm(resolved_hidden)
        self.input_dropout = nn.Dropout(resolved_dropout)
        self.conv1 = nn.Conv1d(
            in_channels=resolved_hidden,
            out_channels=resolved_channels,
            kernel_size=resolved_kernel,
            padding=resolved_kernel // 2,
        )
        self.conv2 = nn.Conv1d(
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

    def configure_scalar_mix(self, num_mix_layers: int, do_layer_norm: bool = True) -> None:
        """Dynamically reconfigure ScalarMix depth (e.g. loading legacy single-layer vs 7-layer checkpoints)."""
        resolved = max(1, int(num_mix_layers))
        self.num_mix_layers = resolved
        if resolved > 1:
            device = self.input_norm.weight.device
            dtype = self.input_norm.weight.dtype
            self.scalar_mix = ScalarMix(num_layers=resolved, do_layer_norm=do_layer_norm).to(
                device=device, dtype=dtype
            )
        else:
            self.scalar_mix = None

    def forward(
        self,
        hidden_states: Sequence[torch.Tensor] | torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute token-level BIO logits [Batch, Seq_Len, Num_Classes]."""
        if self.scalar_mix is not None:
            x = self.scalar_mix(hidden_states)
        elif isinstance(hidden_states, torch.Tensor):
            if hidden_states.ndim != 3:
                raise ValueError(
                    f"Expected 3D [Batch, Seq_Len, Hidden] tensor, got shape {tuple(hidden_states.shape)}"
                )
            x = hidden_states
        else:
            x = hidden_states[-1]

        target_dtype = self.input_norm.weight.dtype
        if not torch.is_autocast_enabled(x.device.type) and x.dtype != target_dtype:
            x = x.to(dtype=target_dtype)

        x = self.input_norm(x)
        x = self.input_dropout(x)
        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1).to(dtype=x.dtype)

        # Conv1d operates over [Batch, Channels, Seq_Len]
        x = self.conv1(x.transpose(1, 2))
        x = self.act(x).transpose(1, 2)
        x = self.conv_dropout(x)

        #2 layer conv1d
        x = self.conv2(x.transpose(1, 2))
        x = self.act(x).transpose(1, 2)
        x = self.conv_dropout(x)

        return self.classifier(x)


PIINERHead = TokenConvNERHead
