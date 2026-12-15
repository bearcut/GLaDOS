"""Minimal NumPy-vectorized asymmetric-deficit + log-cost LLM router for Head 2."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_CONFIG = PROJECT_ROOT / "configs" / "models.yaml"
FALLBACK_MODELS_CONFIG = PROJECT_ROOT / "configs" / "model.yaml"

AXIS_ORDER: tuple[str, ...] = (
    "creativity_scope",
    "reasoning",
    "constraint_ct",
    "domain_knowledge",
    "contextual_knowledge",
)


@dataclass(frozen=True, slots=True)
class RankedCandidate:
    model_id: str
    name: str
    tier: str
    loss: float
    risk: float
    norm_cost: float
    blended_cost: float


@dataclass(frozen=True, slots=True)
class RouteDecision:
    model_id: str
    name: str
    tier: str
    loss: float
    risk: float
    norm_cost: float
    blended_cost: float
    lambda_cost: float
    ranked: tuple[RankedCandidate, ...]

    def to_dict(self, include_ranked: bool = False) -> dict[str, Any]:
        data = {
            "model_id": self.model_id,
            "name": self.name,
            "tier": self.tier,
            "loss": self.loss,
            "risk": self.risk,
            "norm_cost": self.norm_cost,
            "blended_cost": self.blended_cost,
            "lambda_cost": self.lambda_cost,
        }
        if include_ranked:
            data["ranked"] = [asdict(c) for c in self.ranked]
        return data


def _resolve_config_path(config_path: str | Path | None) -> Path:
    if config_path is not None:
        p = Path(config_path)
        return p if p.is_absolute() else (PROJECT_ROOT / p)
    if DEFAULT_MODELS_CONFIG.exists():
        return DEFAULT_MODELS_CONFIG
    return FALLBACK_MODELS_CONFIG


def extract_enabled_models(cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    """
    Collect enabled model entries from `groups` (or legacy top-level `models`).
    When a group has `enabled: false`, every model inside that group is skipped
    regardless of its individual `enabled` flag.
    """
    enabled: list[dict[str, Any]] = []
    groups = cfg.get("groups")
    if isinstance(groups, Mapping):
        for group_name, group_cfg in groups.items():
            if not isinstance(group_cfg, Mapping):
                continue
            if not bool(group_cfg.get("enabled", True)):
                continue
            for m in group_cfg.get("models") or []:
                if bool(m.get("enabled", True)):
                    enabled.append({**m, "group": str(group_name)})
    elif isinstance(groups, list):
        for idx, group_cfg in enumerate(groups):
            if not isinstance(group_cfg, Mapping):
                continue
            if not bool(group_cfg.get("enabled", True)):
                continue
            group_name = str(group_cfg.get("name", f"group_{idx}"))
            for m in group_cfg.get("models") or []:
                if bool(m.get("enabled", True)):
                    enabled.append({**m, "group": group_name})

    # Backward-compatible support for ungrouped top-level `models` lists
    for m in cfg.get("models") or []:
        if bool(m.get("enabled", True)):
            enabled.append({**m, "group": str(m.get("group", "default"))})

    return enabled


def _coerce_prompt_vector(
    prompt_vec: Mapping[str, float] | Sequence[float] | np.ndarray,
) -> np.ndarray:
    if isinstance(prompt_vec, Mapping):
        arr = np.array(
            [float(prompt_vec[axis]) for axis in AXIS_ORDER], dtype=np.float64
        )
    else:
        arr = np.asarray(prompt_vec, dtype=np.float64).reshape(-1)
        if arr.shape != (5,):
            raise ValueError(f"Expected 5D prompt vector, got shape {arr.shape}")
    return np.clip(arr, 0.0, 1.0)


class ModelRouter:
    """
    Lightweight, vectorized LLM selector minimizing asymmetric capability-deficit risk
    plus log-normalized blended token cost.
    """

    def __init__(self, config_path: str | Path | None = None):
        self.config_path = _resolve_config_path(config_path)
        self.reload()

    def reload(self) -> None:
        """Load or reload configs/models.yaml and precompute NumPy routing arrays."""
        with open(self.config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

        routing_cfg = cfg["routing"]
        self.default_lambda_cost = float(routing_cfg["lambda_cost"])
        self.cost_floor_per_1m = float(routing_cfg["cost_floor_per_1m"])

        cost_blend = routing_cfg["cost_blend"]
        input_w = float(cost_blend["input_weight"])
        output_w = float(cost_blend["output_weight"])

        axis_w_cfg = routing_cfg["axis_weights"]
        self.axis_weights = np.array(
            [float(axis_w_cfg[axis]) for axis in AXIS_ORDER], dtype=np.float64
        )

        enabled_models = extract_enabled_models(cfg)
        if not enabled_models:
            raise ValueError(f"No enabled models found in {self.config_path}")

        self.model_ids: list[str] = [str(m["id"]) for m in enabled_models]
        self.model_names: list[str] = [str(m["name"]) for m in enabled_models]
        self.model_tiers: list[str] = [str(m["tier"]) for m in enabled_models]
        self.model_groups: list[str] = [str(m.get("group", "default")) for m in enabled_models]
        self.context_lengths: list[int] = [
            int(m.get("context_length", 0)) for m in enabled_models
        ]

        self.capabilities = np.array(
            [
                [float(m["capabilities"][axis]) for axis in AXIS_ORDER]
                for m in enabled_models
            ],
            dtype=np.float64,
        )

        blended_costs = np.array(
            [
                input_w * float(m["pricing"]["input_per_1m"])
                + output_w * float(m["pricing"]["output_per_1m"])
                for m in enabled_models
            ],
            dtype=np.float64,
        )
        self.blended_costs = blended_costs

        k_max = float(np.max(blended_costs))
        eps = self.cost_floor_per_1m
        if k_max <= 0.0:
            self.norm_costs = np.zeros_like(blended_costs)
        else:
            self.norm_costs = np.log1p(blended_costs / eps) / np.log1p(k_max / eps)

    def route(
        self,
        prompt_vec: Mapping[str, float] | Sequence[float] | np.ndarray,
        lambda_cost: float | None = None,
        include_ranked: bool = True,
    ) -> RouteDecision:
        """Select the lowest-loss enabled LLM for a 5D complexity vector in [0.0, 1.0]^5."""
        lam = self.default_lambda_cost if lambda_cost is None else float(lambda_cost)
        p = _coerce_prompt_vector(prompt_vec)

        # Asymmetric capability deficit: only penalize where prompt exceeds model capability.
        deficit = np.maximum(0.0, p[None, :] - self.capabilities)
        risks = np.sum(self.axis_weights[None, :] * (deficit**2), axis=1)
        losses = risks + (lam * self.norm_costs)

        order = np.argsort(losses, kind="mergesort")
        best_idx = int(order[0])

        ranked: tuple[RankedCandidate, ...] = ()
        if include_ranked:
            ranked = tuple(
                RankedCandidate(
                    model_id=self.model_ids[idx],
                    name=self.model_names[idx],
                    tier=self.model_tiers[idx],
                    loss=float(losses[idx]),
                    risk=float(risks[idx]),
                    norm_cost=float(self.norm_costs[idx]),
                    blended_cost=float(self.blended_costs[idx]),
                )
                for idx in order
            )

        return RouteDecision(
            model_id=self.model_ids[best_idx],
            name=self.model_names[best_idx],
            tier=self.model_tiers[best_idx],
            loss=float(losses[best_idx]),
            risk=float(risks[best_idx]),
            norm_cost=float(self.norm_costs[best_idx]),
            blended_cost=float(self.blended_costs[best_idx]),
            lambda_cost=lam,
            ranked=ranked,
        )

    def route_batch(
        self,
        prompt_vecs: Sequence[Sequence[float]] | np.ndarray,
        lambda_cost: float | None = None,
    ) -> list[RouteDecision]:
        """Vectorized batch routing for dry-run evaluation and batch proxy execution."""
        lam = self.default_lambda_cost if lambda_cost is None else float(lambda_cost)
        P = np.clip(np.asarray(prompt_vecs, dtype=np.float64), 0.0, 1.0)
        if P.ndim != 2 or P.shape[1] != 5:
            raise ValueError(f"Expected [Batch, 5] array, got shape {P.shape}")

        # [Batch, 1, 5] - [1, M, 5] -> [Batch, M, 5]
        deficit = np.maximum(0.0, P[:, None, :] - self.capabilities[None, :, :])
        risks = np.sum(self.axis_weights[None, None, :] * (deficit**2), axis=2)
        losses = risks + (lam * self.norm_costs[None, :])
        best_indices = np.argmin(losses, axis=1)

        decisions: list[RouteDecision] = []
        for row_i, m_idx in enumerate(best_indices.tolist()):
            decisions.append(
                RouteDecision(
                    model_id=self.model_ids[m_idx],
                    name=self.model_names[m_idx],
                    tier=self.model_tiers[m_idx],
                    loss=float(losses[row_i, m_idx]),
                    risk=float(risks[row_i, m_idx]),
                    norm_cost=float(self.norm_costs[m_idx]),
                    blended_cost=float(self.blended_costs[m_idx]),
                    lambda_cost=lam,
                    ranked=(),
                )
            )
        return decisions


if __name__ == "__main__":
    import time

    router = ModelRouter()
    tests = [
        ("Trivial prompt", [0.1, 0.1, 0.1, 0.1, 0.1]),
        ("Hard reasoning/coding", [0.1, 0.95, 0.6, 0.9, 0.4]),
        ("Creative writing", [0.95, 0.2, 0.5, 0.2, 0.3]),
    ]

    for label, vec in tests:
        res = router.route(vec)
        print(
            f"[{label:<22}] -> {res.model_id} ({res.tier}) | "
            f"loss={res.loss:.4f} (risk={res.risk:.4f}, norm_cost={res.norm_cost:.4f}, "
            f"blended=${res.blended_cost:.3f}/1M)"
        )
        for rank_i, cand in enumerate(res.ranked[:3], start=1):
            print(
                f"    #{rank_i} {cand.model_id:<30} ({cand.tier:<14}) "
                f"loss={cand.loss:.4f} risk={cand.risk:.4f} cost={cand.norm_cost:.4f}"
            )

    # Latency micro-benchmark (1,000 single route calls)
    sample_vec = np.array([0.1, 0.95, 0.6, 0.9, 0.4])
    t0 = time.perf_counter()
    for _ in range(1000):
        router.route(sample_vec, include_ranked=False)
    per_call_ms = ((time.perf_counter() - t0) / 1000.0) * 1000.0
    print(f"\nAverage single route() latency: {per_call_ms:.4f} ms")
