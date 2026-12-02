"""Head 1: Prompt injection & jailbreak classification head."""

import torch
from torch import nn


class InjectionHead(nn.Module):
    """Binary classification head ([Benign, Injection]) over the [CLS] representation."""

    def __init__(
        self,
        hidden_size: int = 768,
        bottleneck_size: int = 256,
        num_classes: int = 2,
        dropout: float = 0.1,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, bottleneck_size),
            nn.GELU(),
            nn.LayerNorm(bottleneck_size),
            nn.Dropout(dropout),
            nn.Linear(bottleneck_size, num_classes),
        )
        if dtype is not None:
            self.to(dtype=dtype)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Compute binary [Benign, Injection] logits from [CLS] embeddings.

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
