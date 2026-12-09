"""Head 3: Token-level PII & secrets NER head (12-class IO schema + ScalarMix)."""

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


def build_io_labels(entity_types: Sequence[str] = PII_ENTITY_TYPES) -> tuple[str, ...]:
    """Build deterministic IO tag tuple: O followed by I-<TYPE> per entity."""
    return ("O", *(f"I-{ent}" for ent in entity_types))


def build_bio_labels(entity_types: Sequence[str] = PII_ENTITY_TYPES) -> tuple[str, ...]:
    """Build deterministic BIO tag tuple: O followed by B-<TYPE>, I-<TYPE> per entity."""
    labels: list[str] = ["O"]
    for ent in entity_types:
        labels.append(f"B-{ent}")
        labels.append(f"I-{ent}")
    return tuple(labels)


def build_pii_labels(
    entity_types: Sequence[str] = PII_ENTITY_TYPES,
    scheme: str = "io",
) -> tuple[str, ...]:
    norm_scheme = scheme.strip().lower()
    if norm_scheme == "io":
        return build_io_labels(entity_types)
    if norm_scheme == "bio":
        return build_bio_labels(entity_types)
    raise ValueError(
        f"Unsupported PII tagging scheme {scheme!r}; expected 'io' or 'bio'"
    )


def io_tags_to_bio(tag_seq: Sequence[str]) -> list[str]:
    """
    Convert an active IO/BIO tag sequence into strict IOB2 by promoting the first
    token of every contiguous entity span (`I-<TYPE>`) to `B-<TYPE>`.
    """
    bio_tags: list[str] = []
    prev_ent: str | None = None
    for tag in tag_seq:
        if tag == "O":
            bio_tags.append("O")
            prev_ent = None
        else:
            ent = tag.split("-", 1)[1] if "-" in tag else tag
            prefix = "B" if ent != prev_ent else "I"
            bio_tags.append(f"{prefix}-{ent}")
            prev_ent = ent
    return bio_tags


PII_IO_LABELS: tuple[str, ...] = build_io_labels(PII_ENTITY_TYPES)
PII_IO_LABEL2ID: dict[str, int] = {lbl: idx for idx, lbl in enumerate(PII_IO_LABELS)}
PII_IO_ID2LABEL: dict[int, str] = {idx: lbl for idx, lbl in enumerate(PII_IO_LABELS)}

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

    def forward(
        self, hidden_states: Sequence[torch.Tensor] | torch.Tensor
    ) -> torch.Tensor:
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
                raise ValueError(
                    f"Expected 3D or 4D tensor in ScalarMix, got shape {tuple(hidden_states.shape)}"
                )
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
        return self.gamma.float() * torch.sum(
            norm_weights.view(-1, 1, 1, 1) * stacked, dim=0
        )


class TokenConvNERHead(nn.Module):
    """
    Lightweight 1D-convolution token classification head with optional ScalarMix over
    the last K transformer layers. Default scheme is 12-class IO (`O` + 11 `I-<TYPE>`).

    Architecture:
      (ScalarMix(K=7) if num_mix_layers > 1 else single hidden_state) ->
      LayerNorm(768) -> Dropout(0.1) -> mask padding tokens ->
      Conv1d(768, 256, kernel_size=3, padding=1) -> GELU -> Dropout(0.1) ->
      Linear(256, num_classes) outputting raw logits [B, L, num_classes].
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
        tagging_scheme: str | None = None,
        entity_types: Sequence[str] | None = None,
        dtype: str | torch.dtype | None = None,
        config_path: str | Path | None = None,
    ):
        super().__init__()
        model_cfg = load_model_config(config_path)
        heads_cfg = model_cfg["heads"]

        resolved_hidden = int(
            model_cfg["hidden_size"] if hidden_size is None else hidden_size
        )
        resolved_channels = int(
            heads_cfg.get("pii_bottleneck_size", 256)
            if conv_channels is None
            else conv_channels
        )
        resolved_entities = tuple(
            heads_cfg.get("pii_entities", PII_ENTITY_TYPES)
            if entity_types is None
            else entity_types
        )
        resolved_scheme = (
            str(
                heads_cfg.get("pii_tagging_scheme", "io")
                if tagging_scheme is None
                else tagging_scheme
            )
            .strip()
            .lower()
        )
        resolved_labels = build_pii_labels(resolved_entities, scheme=resolved_scheme)
        resolved_classes = int(
            heads_cfg.get("num_pii_classes", len(resolved_labels))
            if num_classes is None
            else num_classes
        )
        if resolved_classes != len(resolved_labels):
            raise ValueError(
                f"num_classes ({resolved_classes}) does not match {resolved_scheme.upper()} schema size "
                f"({len(resolved_labels)}) for entities {resolved_entities}"
            )
        resolved_kernel = int(
            heads_cfg.get("pii_kernel_size", 3) if kernel_size is None else kernel_size
        )
        resolved_dropout = float(model_cfg["dropout"] if dropout is None else dropout)
        resolved_mix_layers = int(
            heads_cfg.get("pii_scalar_mix_layers", 7)
            if num_mix_layers is None
            else num_mix_layers
        )
        resolved_mix_ln = bool(
            heads_cfg.get("pii_scalar_mix_layer_norm", True)
            if scalar_mix_layer_norm is None
            else scalar_mix_layer_norm
        )
        resolved_dtype = resolve_dtype(dtype)

        self.hidden_size: int = resolved_hidden
        self.conv_channels: int = resolved_channels
        self.kernel_size: int = resolved_kernel
        self.entity_types: tuple[str, ...] = resolved_entities
        self.tagging_scheme: str = resolved_scheme
        self.labels: tuple[str, ...] = resolved_labels
        self.bio_labels: tuple[str, ...] = resolved_labels
        self.label2id: dict[str, int] = {
            lbl: idx for idx, lbl in enumerate(resolved_labels)
        }
        self.id2label: dict[int, str] = {
            idx: lbl for idx, lbl in enumerate(resolved_labels)
        }
        self.num_classes: int = resolved_classes
        self.num_mix_layers: int = max(1, resolved_mix_layers)

        self.scalar_mix: ScalarMix | None = (
            ScalarMix(num_layers=self.num_mix_layers, do_layer_norm=resolved_mix_ln)
            if self.num_mix_layers > 1
            else None
        )
        self.input_norm = nn.LayerNorm(resolved_hidden)
        self.input_dropout = nn.Dropout(resolved_dropout)
        self.conv: nn.Conv1d | None = None
        self.conv1: nn.Conv1d | None = nn.Conv1d(
            in_channels=resolved_hidden,
            out_channels=resolved_channels,
            kernel_size=resolved_kernel,
            padding=resolved_kernel // 2,
        )
        self.conv2: nn.Conv1d | None = nn.Conv1d(
            in_channels=resolved_channels,
            out_channels=resolved_channels,
            kernel_size=resolved_kernel,
            padding=resolved_kernel // 2,
        )
        self.act = nn.GELU()
        self.conv_dropout = nn.Dropout(resolved_dropout)
        self.classifier = nn.Linear(resolved_channels, resolved_classes)

        if resolved_dtype is not None:
            self.to(dtype=resolved_dtype)

    def configure_scalar_mix(
        self, num_mix_layers: int, do_layer_norm: bool = True
    ) -> None:
        """Dynamically reconfigure ScalarMix depth."""
        resolved = max(1, int(num_mix_layers))
        self.num_mix_layers = resolved
        if resolved > 1:
            device = self.input_norm.weight.device
            dtype = self.input_norm.weight.dtype
            self.scalar_mix = ScalarMix(
                num_layers=resolved, do_layer_norm=do_layer_norm
            ).to(device=device, dtype=dtype)
        else:
            self.scalar_mix = None

    def configure_head_architecture(
        self,
        num_mix_layers: int,
        tagging_scheme: str = "io",
        conv_layers: int = 2,
        do_layer_norm: bool = True,
    ) -> None:
        """Reconfigure ScalarMix depth, Conv1d depth (1 legacy vs 2), and IO/BIO output classes."""
        self.configure_scalar_mix(
            num_mix_layers=num_mix_layers, do_layer_norm=do_layer_norm
        )

        device = self.input_norm.weight.device
        dtype = self.input_norm.weight.dtype
        pad = self.kernel_size // 2
        if int(conv_layers) == 1:
            if self.conv is None:
                self.conv = nn.Conv1d(
                    in_channels=self.hidden_size,
                    out_channels=self.conv_channels,
                    kernel_size=self.kernel_size,
                    padding=pad,
                ).to(device=device, dtype=dtype)
            self.conv1 = None
            self.conv2 = None
        else:
            self.conv = None
            if self.conv1 is None:
                self.conv1 = nn.Conv1d(
                    in_channels=self.hidden_size,
                    out_channels=self.conv_channels,
                    kernel_size=self.kernel_size,
                    padding=pad,
                ).to(device=device, dtype=dtype)
            if self.conv2 is None:
                self.conv2 = nn.Conv1d(
                    in_channels=self.conv_channels,
                    out_channels=self.conv_channels,
                    kernel_size=self.kernel_size,
                    padding=pad,
                ).to(device=device, dtype=dtype)

        scheme = tagging_scheme.strip().lower()
        labels = build_pii_labels(self.entity_types, scheme=scheme)
        self.tagging_scheme = scheme
        self.labels = labels
        self.bio_labels = labels
        self.label2id = {lbl: idx for idx, lbl in enumerate(labels)}
        self.id2label = {idx: lbl for idx, lbl in enumerate(labels)}
        if self.num_classes != len(labels):
            self.num_classes = len(labels)
            self.classifier = nn.Linear(self.conv_channels, self.num_classes).to(
                device=device, dtype=dtype
            )

    def load_checkpoint_state(
        self, ckpt: dict[str, object], target_dtype: torch.dtype | None = None
    ) -> None:
        """Infer ScalarMix depth, Conv depth, and IO/BIO scheme from checkpoint dict and load weights cleanly."""
        pii_raw = ckpt["pii_head_state_dict"]
        inferred_mix = ckpt.get("pii_scalar_mix_layers")
        if inferred_mix is None:
            inferred_mix = (
                int(pii_raw["scalar_mix.weights"].shape[0])
                if "scalar_mix.weights" in pii_raw
                else 1
            )

        inferred_scheme = ckpt.get("pii_tagging_scheme")
        if inferred_scheme is None and "classifier.weight" in pii_raw:
            out_dim = int(pii_raw["classifier.weight"].shape[0])
            inferred_scheme = "io" if out_dim == len(self.entity_types) + 1 else "bio"
        inferred_scheme = str(inferred_scheme or "bio")

        inferred_conv_layers = (
            1 if ("conv.weight" in pii_raw and "conv1.weight" not in pii_raw) else 2
        )

        self.configure_head_architecture(
            num_mix_layers=int(inferred_mix),
            tagging_scheme=inferred_scheme,
            conv_layers=inferred_conv_layers,
        )
        load_dtype = (
            next(self.parameters()).dtype if target_dtype is None else target_dtype
        )
        state = {
            k: v.to(dtype=load_dtype) if v.is_floating_point() else v
            for k, v in pii_raw.items()
        }
        self.load_state_dict(state)

    def forward(
        self,
        hidden_states: Sequence[torch.Tensor] | torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute token-level logits [Batch, Seq_Len, Num_Classes]."""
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

        if self.conv is not None:
            # Legacy 1-layer Conv1d checkpoint compatibility
            x = self.conv(x.transpose(1, 2))
            x = self.act(x).transpose(1, 2)
            x = self.conv_dropout(x)
        else:
            # Conv1d operates over [Batch, Channels, Seq_Len]
            x = self.conv1(x.transpose(1, 2))
            x = self.act(x).transpose(1, 2)
            x = self.conv_dropout(x)

            # 2 layer conv1d
            x = self.conv2(x.transpose(1, 2))
            x = self.act(x).transpose(1, 2)
            x = self.conv_dropout(x)

        return self.classifier(x)


PIINERHead = TokenConvNERHead
