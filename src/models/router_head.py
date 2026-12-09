"""Head 2: 5D continuous complexity routing regression head."""

from pathlib import Path

import torch
from torch import nn

from models._config import load_model_config, resolve_dtype


class RouterHead(nn.Module):
    """
    2-layer Bottleneck MLP over [CLS] outputting raw logits for 5 continuous
    complexity dimensions:
      [creativity_scope, reasoning, constraint_ct, domain_knowledge, contextual_knowledge]

    Forward returns raw logits (no Sigmoid) for numerically stable BCEWithLogitsLoss.
    Use `predict_scores()` for bounded [0.0, 1.0]^5 probabilities at inference.
    """

    def __init__(
        self,
        hidden_size: int | None = None,
        bottleneck_size: int | None = None,
        num_outputs: int | None = None,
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
            heads_cfg["routing_bottleneck_size"]
            if bottleneck_size is None
            else bottleneck_size
        )
        resolved_outputs = (
            heads_cfg["num_routing_outputs"] if num_outputs is None else num_outputs
        )
        resolved_dropout = model_cfg["dropout"] if dropout is None else dropout
        resolved_dtype = resolve_dtype(dtype)

        self.dimensions: tuple[str, ...] = tuple(heads_cfg["routing_dimensions"])
        self.regressor = nn.Sequential(
            nn.Linear(resolved_hidden, resolved_bottleneck),
            nn.GELU(),
            nn.LayerNorm(resolved_bottleneck),
            nn.Dropout(resolved_dropout),
            nn.Linear(resolved_bottleneck, resolved_outputs),
        )
        if resolved_dtype is not None:
            self.to(dtype=resolved_dtype)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Compute raw 5D logits from [CLS] vectors or full sequence hidden states."""
        if hidden_states.ndim == 3:
            cls_embedding = hidden_states[:, 0, :]
        elif hidden_states.ndim == 2:
            cls_embedding = hidden_states
        else:
            raise ValueError(
                f"Expected 2D [Batch, Hidden] or 3D [Batch, Seq_Len, Hidden] tensor, "
                f"got shape {tuple(hidden_states.shape)}"
            )
        return self.regressor(cls_embedding)

    @torch.no_grad()
    def predict_scores(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return bounded [0.0, 1.0]^5 complexity predictions."""
        return torch.sigmoid(self.forward(hidden_states).float())
