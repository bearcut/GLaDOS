"""Head 1: Text security classification head (prompt injection & direct illicit prompts)."""

from pathlib import Path

import torch
from torch import nn

from models._config import load_model_config, resolve_dtype


class SecurityHead(nn.Module):
    """Binary classification head ([Benign, Unsafe]) over the [CLS] representation."""

    def __init__(
        self,
        hidden_size: int | None = None,
        bottleneck_size: int | None = None,
        num_classes: int | None = None,
        dropout: float | None = None,
        dtype: str | torch.dtype | None = None,
        config_path: str | Path | None = None,
    ):
        super().__init__()
        model_cfg = load_model_config(config_path)
        heads_cfg = model_cfg["heads"]

        resolved_hidden = (
            model_cfg["hidden_size"] if hidden_size is None else hidden_size
        )
        resolved_bottleneck = (
            heads_cfg["security_bottleneck_size"]
            if bottleneck_size is None
            else bottleneck_size
        )
        resolved_classes = (
            heads_cfg["num_security_classes"] if num_classes is None else num_classes
        )
        resolved_dropout = model_cfg["dropout"] if dropout is None else dropout
        resolved_dtype = resolve_dtype(dtype)

        self.classifier = nn.Sequential(
            nn.Linear(resolved_hidden, resolved_bottleneck),
            nn.GELU(),
            nn.LayerNorm(resolved_bottleneck),
            nn.Dropout(resolved_dropout),
            nn.Linear(resolved_bottleneck, resolved_classes),
        )
        if resolved_dtype is not None:
            self.to(dtype=resolved_dtype)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Compute binary [Benign, Unsafe] logits from [CLS] embeddings.

        Accepts either full sequence hidden states [Batch, Seq_Len, Hidden]
        (slices [:, 0, :]) or pre-pooled [CLS] vectors [Batch, Hidden].
        """
        if hidden_states.ndim == 3:
            cls_embedding = hidden_states[:, 0, :]
        elif hidden_states.ndim == 2:
            cls_embedding = hidden_states
        else:
            raise ValueError(
                f"Expected 2D [Batch, Hidden] or 3D [Batch, Seq_Len, Hidden] tensor, "
                f"got shape {tuple(hidden_states.shape)}"
            )

        return self.classifier(cls_embedding)
