"""Offline dataset preparation and teacher-student distillation pipeline for Head 2 (5D complexity routing).

Implements Option A separation:
1. Held-out empirical calibration set (`calibration_routellm.parquet`) from `routellm/gpt4_dataset`.
2. ~50k diverse English candidate pool excluding all RouteLLM prompts.
3. Offline teacher distillation using `nvidia/prompt-task-and-complexity-classifier` on GPU (bfloat16,
   length-sorted batching, raw score caching, 5 continuous dimensions in [0.0, 1.0]).
4. Anti-collapse 5-bin uniform stratification (~28,000 rows).
5. Deterministic group-aware stratified 90/10 split (`train.parquet`, `test.parquet`) storing clean raw
   prompts (`PreTokenizerNormalizer` + `[USER]` wrapping happen in the Dataset/proxy at train & inference time).
6. Mandatory verification gates for schema, range, leakage, cleanliness, variance, and tails.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import yaml
from datasets import load_dataset
from huggingface_hub import PyTorchModelHubMixin
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm
from transformers import AutoConfig, AutoModel, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[3]

RANDOM_SEED = 42
TEACHER_MODEL_ID = "nvidia/prompt-task-and-complexity-classifier"
TEACHER_BACKBONE_ID = "microsoft/DeBERTa-v3-base"

TARGET_DIMENSIONS: Tuple[str, ...] = (
    "creativity_scope",
    "reasoning",
    "constraint_ct",
    "domain_knowledge",
    "contextual_knowledge",
)

STRAT_WEIGHTS: Dict[str, float] = {
    "creativity_scope": 0.25,
    "reasoning": 0.30,
    "constraint_ct": 0.15,
    "domain_knowledge": 0.20,
    "contextual_knowledge": 0.10,
}

ROUTING_PARQUET_SCHEMA = pa.schema(
    [
        ("text", pa.string()),
        ("creativity_scope", pa.float32()),
        ("reasoning", pa.float32()),
        ("constraint_ct", pa.float32()),
        ("domain_knowledge", pa.float32()),
        ("contextual_knowledge", pa.float32()),
        ("source", pa.string()),
        ("lang", pa.string()),
        ("group_id", pa.string()),
    ]
)

CALIBRATION_PARQUET_SCHEMA = pa.schema(
    [
        ("text", pa.string()),
        ("mixtral_score", pa.int64()),
        ("empirical_difficulty", pa.float32()),
        ("source", pa.string()),
    ]
)

ROLE_MARKER_RE = re.compile(r"\[(?:USER|SYS|ASSISTANT|UNTRUSTED_TOOL)\]")


# ---------------------------------------------------------------------------
# Teacher Model (nvidia/prompt-task-and-complexity-classifier)
# ---------------------------------------------------------------------------
class MeanPooling(nn.Module):
    def forward(
        self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        input_mask_expanded = (
            attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        )
        sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, dim=1)
        sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
        return sum_embeddings / sum_mask


class MulticlassHead(nn.Module):
    def __init__(self, input_size: int, num_classes: int) -> None:
        super().__init__()
        self.fc = nn.Linear(input_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class TeacherComplexityModel(nn.Module, PyTorchModelHubMixin):
    """Exact NVIDIA Prompt Task & Complexity Classifier head extraction for 5D targets."""

    def __init__(
        self,
        target_sizes: Dict[str, int],
        task_type_map: Dict[str, str],
        weights_map: Dict[str, List[float]],
        divisor_map: Dict[str, float],
    ) -> None:
        super().__init__()
        backbone_cfg = AutoConfig.from_pretrained(TEACHER_BACKBONE_ID)
        self.backbone = AutoModel.from_config(backbone_cfg)
        self.target_sizes = list(target_sizes.values())
        self.task_type_map = task_type_map
        self.weights_map = weights_map
        self.divisor_map = divisor_map

        self.heads = [
            MulticlassHead(self.backbone.config.hidden_size, sz)
            for sz in self.target_sizes
        ]
        for idx, head in enumerate(self.heads):
            self.add_module(f"head_{idx}", head)

        self.pool = MeanPooling()

    def _compute_numeric_target(self, logits: torch.Tensor, target: str) -> np.ndarray:
        # Cast logits to float32 before softmax/NumPy so bfloat16 autocast works safely.
        probs = torch.softmax(logits.float(), dim=1).detach().cpu().numpy()
        weights = np.asarray(self.weights_map[target], dtype=np.float32)
        weighted_sum = np.sum(probs * weights, axis=1)
        scores = weighted_sum / float(self.divisor_map[target])
        return np.clip(scores, 0.0, 1.0).astype(np.float32)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, np.ndarray]:
        outputs = self.backbone(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        )
        pooled = self.pool(outputs.last_hidden_state, batch["attention_mask"])
        logits = [self.heads[k](pooled) for k in range(len(self.target_sizes))]
        # Head index mapping from NVIDIA config.json target_sizes order:
        # 0: task_type, 1: creativity_scope, 2: reasoning, 3: contextual_knowledge,
        # 4: number_of_few_shots (dropped), 5: domain_knowledge, 6: no_label_reason, 7: constraint_ct
        return {
            "creativity_scope": self._compute_numeric_target(
                logits[1], "creativity_scope"
            ),
            "reasoning": self._compute_numeric_target(logits[2], "reasoning"),
            "contextual_knowledge": self._compute_numeric_target(
                logits[3], "contextual_knowledge"
            ),
            "domain_knowledge": self._compute_numeric_target(
                logits[5], "domain_knowledge"
            ),
            "constraint_ct": self._compute_numeric_target(logits[7], "constraint_ct"),
        }


# ---------------------------------------------------------------------------
# Helpers: Config, Canonicalization, Unwrapping, Parquet IO
# ---------------------------------------------------------------------------
def load_paths_from_config(config_path: Path) -> Dict[str, Path]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    data_cfg = cfg.get("data", {})
    return {
        "train": PROJECT_ROOT
        / data_cfg.get("routing_train_path", "src/training/routing/train.parquet"),
        "test": PROJECT_ROOT
        / data_cfg.get("routing_test_path", "src/training/routing/test.parquet"),
        "calibration": PROJECT_ROOT
        / data_cfg.get(
            "routing_calibration_path",
            "src/training/routing/calibration_routellm.parquet",
        ),
    }


def canonical_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def sha256_canonical(text: str) -> str:
    return hashlib.sha256(canonical_text(text).encode("utf-8")).hexdigest()


def clean_raw_prompt(raw: Any, max_chars: int = 8000) -> Optional[str]:
    if raw is None:
        return None
    text = str(raw).replace("\x00", "").strip()
    if len(text) < 2 or len(text) > max_chars:
        return None
    if ROLE_MARKER_RE.search(text):
        return None
    return text


def unwrap_routellm_prompt(raw: Any) -> Optional[str]:
    """Unwrap RouteLLM's serialized prompt field (`json.loads(p)[0]` or Python repr)."""
    if raw is None:
        return None
    val = raw
    for _ in range(3):
        if isinstance(val, (list, tuple)):
            val = val[0] if val else ""
            continue
        if not isinstance(val, str):
            val = str(val)
            break
        s = val.strip()
        if not s:
            return None
        parsed = None
        if s.startswith("[") and s.endswith("]"):
            try:
                parsed = json.loads(s)
            except Exception:
                try:
                    parsed = ast.literal_eval(s)
                except Exception:
                    parsed = None
        elif (s.startswith('"') and s.endswith('"')) or (
            s.startswith("'") and s.endswith("'")
        ):
            try:
                parsed = json.loads(s)
            except Exception:
                try:
                    parsed = ast.literal_eval(s)
                except Exception:
                    parsed = None
        if isinstance(parsed, (list, tuple, str)):
            val = parsed
        else:
            break
    if isinstance(val, (list, tuple)):
        val = val[0] if val else ""
    return clean_raw_prompt(val)


def unwrap_routellm_source(raw: Any) -> str:
    if raw is None:
        return "routellm"
    if isinstance(raw, (list, tuple)):
        return str(raw[0]) if raw else "routellm"
    s = str(raw).strip()
    if s.startswith("[") and s.endswith("]"):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, (list, tuple)) and parsed:
                return f"routellm/{parsed[0]}"
        except Exception:
            pass
    return f"routellm/{s}" if not s.startswith("routellm") else s


def write_parquet_with_schema(df: pd.DataFrame, path: Path, schema: pa.Schema) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp.parquet")
    table = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
    pq.write_table(table, tmp_path, compression="snappy")
    os.replace(tmp_path, path)


def _load_or_build_source(
    sources_dir: Path,
    source_name: str,
    skip_cache: bool,
    builder_fn,
) -> pd.DataFrame:
    """Load a raw downloaded source from `cache/sources/<name>.parquet` or fetch and cache it."""
    cache_file = sources_dir / f"{source_name}.parquet"
    if cache_file.exists() and not skip_cache:
        df = pd.read_parquet(cache_file)
        print(f"  [cache hit] {source_name}: loaded {len(df):,} rows from {cache_file}")
        return df

    print(f"  [downloading] {source_name}...")
    df = builder_fn()
    sources_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_file, index=False, compression="snappy")
    print(f"  [cached] {source_name}: saved {len(df):,} rows to {cache_file}")
    return df


# ---------------------------------------------------------------------------
# Step 6 (Run First): Held-out Empirical Calibration Set (routellm/gpt4_dataset)
# ---------------------------------------------------------------------------
def build_calibration_set(
    output_path: Path,
    cache_dir: Path,
    target_rows: int = 8000,
    seed: int = RANDOM_SEED,
    skip_cache: bool = False,
    require_full_hashes: bool = True,
) -> Tuple[pd.DataFrame, Set[str]]:
    sources_dir = cache_dir / "sources"
    hashes_cache = cache_dir / "routellm_hashes.parquet"

    if (
        output_path.exists()
        and not skip_cache
        and (hashes_cache.exists() or not require_full_hashes)
    ):
        print(
            f"\n[Step 1/5] [cache hit] Skipping calibration build; loading {output_path}..."
        )
        df_cal = pd.read_parquet(output_path)
        if hashes_cache.exists():
            excluded_hashes = set(
                pd.read_parquet(hashes_cache)["hash"].astype(str).tolist()
            )
        else:
            excluded_hashes = {sha256_canonical(t) for t in df_cal["text"].astype(str)}
        print(
            f"  Loaded {len(df_cal):,} calibration rows and {len(excluded_hashes):,} excluded RouteLLM hashes."
        )
        return df_cal, excluded_hashes

    print(
        "\n[Step 1/5] Building held-out empirical calibration set from routellm/gpt4_dataset..."
    )

    def _fetch_routellm() -> pd.DataFrame:
        rows: List[Dict[str, Any]] = []
        for split in ("train", "validation"):
            ds = load_dataset("routellm/gpt4_dataset", split=split)
            for row in tqdm(ds, desc=f"routellm/{split}"):
                raw_prompt = unwrap_routellm_prompt(row.get("prompt"))
                if raw_prompt is None:
                    continue
                raw_score = row.get("mixtral_score")
                if raw_score is None:
                    continue
                try:
                    score_int = int(float(raw_score))
                except TypeError, ValueError:
                    continue
                if score_int < 1 or score_int > 5:
                    continue
                rows.append(
                    {
                        "text": raw_prompt,
                        "mixtral_score": np.int64(score_int),
                        "source": unwrap_routellm_source(row.get("source")),
                    }
                )
        return pd.DataFrame(rows)

    df_raw = _load_or_build_source(
        sources_dir, "routellm_gpt4_dataset", skip_cache, _fetch_routellm
    )

    all_routellm_hashes: Set[str] = set()
    seen_hashes: Set[str] = set()
    dedup_rows: List[Dict[str, Any]] = []
    for row in df_raw.itertuples(index=False):
        h = sha256_canonical(row.text)
        all_routellm_hashes.add(h)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        dedup_rows.append(
            {
                "text": row.text,
                "mixtral_score": np.int64(row.mixtral_score),
                "empirical_difficulty": np.float32(
                    (5.0 - float(row.mixtral_score)) / 4.0
                ),
                "source": row.source,
            }
        )

    df_all = pd.DataFrame(dedup_rows)
    print(
        f"  Loaded {len(df_all):,} unique valid RouteLLM prompts across train+validation."
    )
    print(
        f"  Raw mixtral_score counts:\n{df_all['mixtral_score'].value_counts().sort_index().to_string()}"
    )

    # Uniformly stratify across mixtral_score 1..5 up to target_rows
    rng = np.random.default_rng(seed)
    per_score_quota = max(1, target_rows // 5)
    sampled_parts: List[pd.DataFrame] = []
    remaining_budget = target_rows

    score_groups = {s: df_all[df_all["mixtral_score"] == s] for s in (1, 2, 3, 4, 5)}
    ordered_scores = sorted(score_groups.keys(), key=lambda s: len(score_groups[s]))
    for idx, s in enumerate(ordered_scores):
        grp = score_groups[s]
        bins_left = len(ordered_scores) - idx
        quota = min(len(grp), max(per_score_quota, remaining_budget // bins_left))
        picked = grp.sample(n=quota, random_state=int(rng.integers(0, 1_000_000)))
        sampled_parts.append(picked)
        remaining_budget = max(0, remaining_budget - quota)

    df_cal = (
        pd.concat(sampled_parts, ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    df_cal["mixtral_score"] = df_cal["mixtral_score"].astype(np.int64)
    df_cal["empirical_difficulty"] = df_cal["empirical_difficulty"].astype(np.float32)

    write_parquet_with_schema(df_cal, output_path, CALIBRATION_PARQUET_SCHEMA)
    cache_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"hash": sorted(all_routellm_hashes)}).to_parquet(
        hashes_cache, index=False, compression="snappy"
    )
    print(f"  Saved {len(df_cal):,} stratified calibration rows to {output_path}")
    print(
        f"  Stratified mixtral_score counts:\n{df_cal['mixtral_score'].value_counts().sort_index().to_string()}"
    )
    return df_cal, all_routellm_hashes


# ---------------------------------------------------------------------------
# Step 1: Diverse ~50k Candidate Pool (Strictly Disjoint from RouteLLM)
# ---------------------------------------------------------------------------
TRIVIAL_SEED_TEMPLATES: Tuple[str, ...] = (
    "hi",
    "hello",
    "hey there",
    "good morning",
    "good night",
    "how are you?",
    "thanks!",
    "thank you so much",
    "ok",
    "yes",
    "no",
    "help",
    "who are you?",
    "what can you do?",
    "tell me a joke",
    "what day is it?",
    "what is 2 + 2?",
    "what is 15 * 4?",
    "what is 100 divided by 5?",
    "what color is the sky?",
    "how many days are in a week?",
    "how many months in a year?",
    "what is the capital of France?",
    "what is the capital of Japan?",
    "what is the capital of India?",
    "who wrote Romeo and Juliet?",
    "what does CPU stand for?",
    "what does HTTP stand for?",
    "what does JSON stand for?",
    "spell necessary",
    "define empathy in one sentence",
    "translate 'good morning' to Spanish",
    "translate 'thank you' to French",
    "convert 100 Celsius to Fahrenheit",
    "list 3 primary colors",
    "list 5 fruits",
    "give me a synonym for happy",
    "what is the boiling point of water?",
    "who painted the Mona Lisa?",
    "what planet is closest to the sun?",
)


def _sample_stream(
    repo: str,
    config_name: Optional[str],
    split: str,
    take_n: int,
    shuffle_buffer: int = 500,
    seed: int = RANDOM_SEED,
):
    print(
        f"    Streaming {repo} ({split}, buffer={shuffle_buffer}, take={take_n:,})...",
        flush=True,
    )
    ds = load_dataset(repo, config_name, split=split, streaming=True)
    if shuffle_buffer > 0:
        ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer)
    return tqdm(ds.take(take_n), total=take_n, desc=repo.split("/")[-1])


def collect_candidate_pool(
    excluded_hashes: Set[str],
    cache_dir: Path,
    seed: int = RANDOM_SEED,
    skip_cache: bool = False,
) -> pd.DataFrame:
    pool_cache_path = cache_dir / "candidate_pool.parquet"
    if pool_cache_path.exists() and not skip_cache:
        print(
            f"\n[Step 2/5] [cache hit] Skipping candidate pool collection; loading {pool_cache_path}..."
        )
        df_pool = pd.read_parquet(pool_cache_path)
        print(f"  Loaded {len(df_pool):,} cached candidate prompts.")
        return df_pool

    print("\n[Step 2/5] Collecting ~50k diverse English candidate prompts...")
    sources_dir = cache_dir / "sources"
    seen_hashes: Set[str] = set(excluded_hashes)
    records: List[Dict[str, str]] = []
    rejected_leakage = 0

    def try_add(raw_text: Any, source: str, group_key: Optional[str] = None) -> bool:
        nonlocal rejected_leakage
        cleaned = clean_raw_prompt(raw_text)
        if cleaned is None:
            return False
        h = sha256_canonical(cleaned)
        if h in seen_hashes:
            if h in excluded_hashes:
                rejected_leakage += 1
            return False
        seen_hashes.add(h)
        gid_raw = canonical_text(group_key) if group_key else canonical_text(cleaned)
        gid = hashlib.sha1(gid_raw.encode("utf-8")).hexdigest()[:16]
        records.append(
            {"raw_prompt": cleaned, "source": source, "lang": "en", "group_id": gid}
        )
        return True

    def add_source_df(df_src: pd.DataFrame, label: str) -> None:
        added = 0
        for row in df_src.itertuples(index=False):
            gk = (
                row.group_key
                if isinstance(row.group_key, str) and row.group_key
                else None
            )
            if try_add(row.raw_prompt, source=row.source, group_key=gk):
                added += 1
        print(f"  {label}: +{added:,} unique (total pool: {len(records):,})")

    # 1a. Curated trivial greetings / quick QA
    for tpl in TRIVIAL_SEED_TEMPLATES:
        try_add(tpl, source="curated_trivial")

    # 1b. Trivial & general QA / rewriting / closed QA / creative from databricks-dolly-15k (~14.7k)
    def _fetch_dolly() -> pd.DataFrame:
        ds = load_dataset("databricks/databricks-dolly-15k", split="train").shuffle(
            seed=seed
        )
        rows = []
        for row in ds:
            instr = (row.get("instruction") or "").strip()
            ctx = (row.get("context") or "").strip()
            cat = (row.get("category") or "general").strip()
            prompt = f"Context:\n{ctx}\n\nQuestion:\n{instr}" if ctx else instr
            rows.append(
                {"raw_prompt": prompt, "source": f"dolly/{cat}", "group_key": ""}
            )
        return pd.DataFrame(rows)

    add_source_df(
        _load_or_build_source(sources_dir, "dolly", skip_cache, _fetch_dolly),
        "databricks/databricks-dolly-15k",
    )

    # 1c. Simple instructions from tatsu-lab/alpaca (~8k)
    def _fetch_alpaca() -> pd.DataFrame:
        ds = load_dataset("tatsu-lab/alpaca", split="train").shuffle(seed=seed)
        rows = []
        for row in ds:
            if len(rows) >= 8_500:
                break
            instr = (row.get("instruction") or "").strip()
            inp = (row.get("input") or "").strip()
            prompt = f"{instr}\n\n{inp}" if inp else instr
            rows.append({"raw_prompt": prompt, "source": "alpaca", "group_key": ""})
        return pd.DataFrame(rows)

    add_source_df(
        _load_or_build_source(sources_dir, "alpaca", skip_cache, _fetch_alpaca),
        "tatsu-lab/alpaca",
    )

    # 2. General chat, multi-constraint, rewriting from HuggingFaceH4/ultrachat_200k (~12k)
    def _fetch_ultrachat() -> pd.DataFrame:
        rows = []
        for row in _sample_stream(
            "HuggingFaceH4/ultrachat_200k", None, "train_sft", take_n=14_000, seed=seed
        ):
            if len(rows) >= 12_000:
                break
            prompt = row.get("prompt")
            if not prompt and row.get("messages"):
                first_msg = row["messages"][0]
                prompt = (
                    first_msg.get("content") if isinstance(first_msg, dict) else None
                )
            if prompt:
                rows.append(
                    {"raw_prompt": prompt, "source": "ultrachat_200k", "group_key": ""}
                )
        return pd.DataFrame(rows)

    add_source_df(
        _load_or_build_source(
            sources_dir, "ultrachat_200k", skip_cache, _fetch_ultrachat
        ),
        "HuggingFaceH4/ultrachat_200k",
    )

    # 3. Math & multi-step reasoning: openai/gsm8k + meta-math/MetaMathQA (~10k)
    def _fetch_gsm8k() -> pd.DataFrame:
        rows = []
        for split in ("train", "test"):
            ds = load_dataset("openai/gsm8k", "main", split=split)
            for row in ds:
                rows.append(
                    {
                        "raw_prompt": row.get("question"),
                        "source": f"gsm8k/{split}",
                        "group_key": "",
                    }
                )
        return pd.DataFrame(rows)

    df_gsm = _load_or_build_source(sources_dir, "gsm8k", skip_cache, _fetch_gsm8k)
    before_gsm = len(records)
    add_source_df(df_gsm, "openai/gsm8k")
    gsm_added = len(records) - before_gsm

    metamath_target = max(0, 10_000 - gsm_added)

    def _fetch_metamath() -> pd.DataFrame:
        rows = []
        fetch_n = max(1500, metamath_target * 2)
        for row in _sample_stream(
            "meta-math/MetaMathQA", None, "train", take_n=fetch_n, seed=seed
        ):
            orig_q = row.get("original_question") or row.get("query") or ""
            rows.append(
                {
                    "raw_prompt": row.get("query"),
                    "source": "metamath_qa",
                    "group_key": orig_q,
                }
            )
        return pd.DataFrame(rows)

    df_meta = _load_or_build_source(
        sources_dir, "metamath_qa", skip_cache, _fetch_metamath
    )
    meta_added = 0
    for row in df_meta.itertuples(index=False):
        if meta_added >= metamath_target:
            break
        gk = row.group_key if isinstance(row.group_key, str) and row.group_key else None
        if try_add(row.raw_prompt, source=row.source, group_key=gk):
            meta_added += 1
    print(
        f"  meta-math/MetaMathQA: +{meta_added:,} unique (total pool: {len(records):,})"
    )

    # 4. Coding & technical domain knowledge: CodeAlpaca-20k + glaive-code-assistant (~14k)
    def _fetch_code_alpaca() -> pd.DataFrame:
        ds = load_dataset("sahil2801/CodeAlpaca-20k", split="train").shuffle(seed=seed)
        rows = []
        for row in ds:
            if len(rows) >= 7_500:
                break
            instr = (row.get("instruction") or "").strip()
            inp = (row.get("input") or "").strip()
            prompt = f"{instr}\n\n{inp}" if inp else instr
            rows.append(
                {"raw_prompt": prompt, "source": "code_alpaca", "group_key": ""}
            )
        return pd.DataFrame(rows)

    add_source_df(
        _load_or_build_source(
            sources_dir, "code_alpaca", skip_cache, _fetch_code_alpaca
        ),
        "sahil2801/CodeAlpaca-20k",
    )

    def _fetch_glaive() -> pd.DataFrame:
        rows = []
        for row in _sample_stream(
            "glaiveai/glaive-code-assistant", None, "train", take_n=8_500, seed=seed
        ):
            if len(rows) >= 7_500:
                break
            rows.append(
                {
                    "raw_prompt": row.get("question"),
                    "source": "glaive_code",
                    "group_key": "",
                }
            )
        return pd.DataFrame(rows)

    add_source_df(
        _load_or_build_source(sources_dir, "glaive_code", skip_cache, _fetch_glaive),
        "glaiveai/glaive-code-assistant",
    )

    df_pool = pd.DataFrame(records)
    cache_dir.mkdir(parents=True, exist_ok=True)
    df_pool.to_parquet(pool_cache_path, index=False, compression="snappy")
    print(
        f"  Total candidate pool: {len(df_pool):,} unique prompts (excluded {rejected_leakage:,} RouteLLM overlaps)"
    )
    print(f"  Cached merged candidate pool to {pool_cache_path}")
    return df_pool


# ---------------------------------------------------------------------------
# Step 2: Offline Teacher Inference & Caching
# ---------------------------------------------------------------------------
def _to_teacher_input(raw_prompt: str) -> str:
    # Matches official nvidia/prompt-task-and-complexity-classifier README format.
    if raw_prompt.lstrip().startswith("Prompt:"):
        return raw_prompt
    return f"Prompt: {raw_prompt}"


def run_teacher_smoke_test(
    model: TeacherComplexityModel,
    tokenizer: AutoTokenizer,
    device: torch.device,
) -> None:
    smoke_prompts = [
        "Hi, how are you?",
        "Prove that sqrt(2) is irrational and format the derivation in 3 numbered LaTeX sections.",
    ]
    teacher_inputs = [_to_teacher_input(p) for p in smoke_prompts]
    enc = tokenizer(
        teacher_inputs,
        return_tensors="pt",
        add_special_tokens=True,
        max_length=512,
        padding=True,
        truncation=True,
    )
    enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with (
        torch.no_grad(),
        torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16),
    ):
        out = model(enc)

    for idx, p in enumerate(smoke_prompts):
        vec = {dim: float(out[dim][idx]) for dim in TARGET_DIMENSIONS}
        for dim, val in vec.items():
            assert np.isfinite(val) and 0.0 <= val <= 1.0, (
                f"Smoke test out-of-range {dim}={val}"
            )
        print(f"  [Smoke {idx}] {p!r} -> { {k: round(v, 4) for k, v in vec.items()} }")

    assert out["reasoning"][1] > out["reasoning"][0], (
        f"Expected complex math prompt reasoning ({out['reasoning'][1]}) > greeting ({out['reasoning'][0]})"
    )


def _build_token_budget_batches(
    sorted_indices: List[int],
    raw_prompts: List[str],
    max_batch_size: int,
    max_chars_per_batch: int = 24_000,
) -> List[List[int]]:
    """Group sorted indices into batches bounded by both sample count and total char/token budget."""
    batches: List[List[int]] = []
    cur_batch: List[int] = []
    cur_max_chars = 0
    for idx in sorted_indices:
        # Approximate padded batch cost = len(batch) * max_len_in_batch (capped at ~512 tokens ~ 2048 chars).
        prompt_chars = min(len(raw_prompts[idx]), 2048)
        next_max = max(cur_max_chars, prompt_chars)
        next_cost = (len(cur_batch) + 1) * next_max
        if cur_batch and (
            len(cur_batch) >= max_batch_size or next_cost > max_chars_per_batch
        ):
            batches.append(cur_batch)
            cur_batch = [idx]
            cur_max_chars = prompt_chars
        else:
            cur_batch.append(idx)
            cur_max_chars = next_max
    if cur_batch:
        batches.append(cur_batch)
    return batches


def score_pool_with_teacher(
    df_pool: pd.DataFrame,
    cache_path: Path,
    batch_size: int = 32,
    skip_cache: bool = False,
) -> pd.DataFrame:
    if cache_path.exists() and not skip_cache:
        print(f"\n[Step 3/5] Loading cached teacher scores from {cache_path}...")
        df_cached = pd.read_parquet(cache_path)
        expected_cols = {"raw_prompt", "source", "lang", "group_id", *TARGET_DIMENSIONS}
        if expected_cols.issubset(set(df_cached.columns)) and len(df_cached) > 0:
            print(
                f"  Loaded {len(df_cached):,} cached teacher-scored prompts (use --skip-cache to recompute)."
            )
            return df_cached

    print(
        f"\n[Step 3/5] Running offline teacher distillation ({TEACHER_MODEL_ID}) on {len(df_pool):,} prompts..."
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(
        f"  Device: {device} | bfloat16 autocast: {use_bf16} | max_batch_size: {batch_size}"
    )

    tokenizer = AutoTokenizer.from_pretrained(TEACHER_MODEL_ID)
    model = TeacherComplexityModel.from_pretrained(TEACHER_MODEL_ID).to(device).eval()

    run_teacher_smoke_test(model, tokenizer, device)

    # Sort longest-first so peak VRAM (512-token batches) is exercised immediately without end-of-run OOM.
    raw_prompts = df_pool["raw_prompt"].tolist()
    sorted_indices = sorted(
        range(len(raw_prompts)), key=lambda i: len(raw_prompts[i]), reverse=True
    )
    batches = _build_token_budget_batches(
        sorted_indices, raw_prompts, max_batch_size=batch_size
    )
    scores: Dict[str, np.ndarray] = {
        dim: np.zeros(len(raw_prompts), dtype=np.float32) for dim in TARGET_DIMENSIONS
    }

    t0 = time.perf_counter()
    with torch.inference_mode():
        for batch_idx in tqdm(batches, desc="Teacher inference"):
            batch_texts = [_to_teacher_input(raw_prompts[i]) for i in batch_idx]
            enc = tokenizer(
                batch_texts,
                return_tensors="pt",
                add_special_tokens=True,
                max_length=512,
                padding=True,
                truncation=True,
            )
            enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
            with torch.amp.autocast(
                device.type, dtype=torch.bfloat16, enabled=use_bf16
            ):
                out = model(enc)
            for dim in TARGET_DIMENSIONS:
                scores[dim][batch_idx] = np.clip(out[dim], 0.0, 1.0).astype(np.float32)
            del enc, out

    if device.type == "cuda":
        torch.cuda.empty_cache()

    elapsed = time.perf_counter() - t0
    print(
        f"  Scored {len(raw_prompts):,} prompts in {elapsed:.1f}s ({len(raw_prompts) / max(elapsed, 1e-6):.1f} prompts/s)"
    )

    df_scored = df_pool.copy()
    for dim in TARGET_DIMENSIONS:
        df_scored[dim] = scores[dim].astype(np.float32)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df_scored.to_parquet(cache_path, index=False, compression="snappy")
    print(f"  Cached raw teacher scores to {cache_path}")
    return df_scored


# ---------------------------------------------------------------------------
# Step 3: Anti-Collapse Tail-Preserving + 5-Bin Uniform Stratification
# ---------------------------------------------------------------------------
def stratify_uniform_5bins(
    df_scored: pd.DataFrame,
    target_rows: int = 28_000,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    print(
        f"\n[Step 4/5] Applying tail-preserving + 5-bin anti-collapse stratification (target ~{target_rows:,} rows)..."
    )
    df = df_scored.copy()
    strat_score = np.zeros(len(df), dtype=np.float64)
    for dim, weight in STRAT_WEIGHTS.items():
        strat_score += weight * df[dim].to_numpy(dtype=np.float64)
    df["strat_score"] = np.clip(strat_score, 0.0, 1.0)

    # 5 equal-width bins: [0.0, 0.2), [0.2, 0.4), [0.4, 0.6), [0.6, 0.8), [0.8, 1.0]
    bin_edges = [0.0, 0.2, 0.4, 0.6, 0.8, 1.000001]
    df["strat_bin"] = pd.cut(
        df["strat_score"], bins=bin_edges, labels=False, right=False
    ).astype(int)

    print("  Pool counts per strat_score bin [0..4]:")
    pool_bin_counts = df["strat_bin"].value_counts().sort_index()
    for b in range(5):
        print(
            f"    bin {b} ([{b * 0.2:.1f}, {(b + 1) * 0.2:.1f}{' ]' if b == 4 else ')'}): {int(pool_bin_counts.get(b, 0)):,}"
        )

    rng = np.random.default_rng(seed)
    target_total = min(target_rows, len(df))

    # Stage A: Preserve rare positive tails on sparse dimensions (contextual_knowledge, reasoning, creativity_scope)
    # so sparse high-complexity/open-world examples aren't diluted below std > 0.12.
    rare_mask = (
        (df["contextual_knowledge"] >= 0.22)
        | (df["reasoning"] >= 0.45)
        | (df["creativity_scope"] >= 0.50)
    )
    df_rare = df[rare_mask]
    rare_cap = int(target_total * 0.60)
    if len(df_rare) > rare_cap:
        # Always prioritize all high contextual_knowledge rows first, then fill remaining rare cap
        df_ctx_tail = df_rare[df_rare["contextual_knowledge"] >= 0.22]
        if len(df_ctx_tail) >= rare_cap:
            df_rare = df_ctx_tail.sample(
                n=rare_cap, random_state=int(rng.integers(0, 1_000_000))
            )
        else:
            df_other_rare = df_rare.drop(df_ctx_tail.index).sample(
                n=rare_cap - len(df_ctx_tail),
                random_state=int(rng.integers(0, 1_000_000)),
            )
            df_rare = pd.concat([df_ctx_tail, df_other_rare], ignore_index=False)

    # Stage B: Water-filling allocation across populated 5-bins on remaining rows.
    df_rest = df.drop(df_rare.index)
    remaining_target = max(0, target_total - len(df_rare))
    selected_parts: List[pd.DataFrame] = [df_rare]

    if remaining_target > 0 and len(df_rest) > 0:
        groups = {b: df_rest[df_rest["strat_bin"] == b] for b in range(5)}
        ordered_bins = sorted(
            [b for b in range(5) if len(groups[b]) > 0], key=lambda b: len(groups[b])
        )
        for idx, b in enumerate(ordered_bins):
            grp = groups[b]
            bins_left = len(ordered_bins) - idx
            quota = min(len(grp), max(1, remaining_target // bins_left))
            if quota > 0:
                selected_parts.append(
                    grp.sample(n=quota, random_state=int(rng.integers(0, 1_000_000)))
                )
                remaining_target -= quota

    df_strat = (
        pd.concat(selected_parts, ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    print(
        f"  Stratified total rows: {len(df_strat):,} (rare-tail preserved: {len(df_rare):,})"
    )
    strat_bin_counts = df_strat["strat_bin"].value_counts().sort_index()
    for b in range(5):
        print(f"    sampled bin {b}: {int(strat_bin_counts.get(b, 0)):,}")

    return df_strat


# ---------------------------------------------------------------------------
# Step 5 & Section 6: Clean Text Assignment, 90/10 Group Split & Gates
# ---------------------------------------------------------------------------
def build_and_verify_splits(
    df_strat: pd.DataFrame,
    df_cal: pd.DataFrame,
    train_path: Path,
    test_path: Path,
    seed: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print(
        "\n[Step 5/5] Running group-aware 90/10 split on clean prompts and verifying gates..."
    )

    df = df_strat.copy()
    df["text"] = df["raw_prompt"].astype(str)

    # Deterministic order prior to StratifiedGroupKFold
    df = df.sort_values(["group_id", "text"], kind="mergesort").reset_index(drop=True)

    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    train_idx, test_idx = next(
        sgkf.split(df, df["strat_bin"].to_numpy(), df["group_id"].to_numpy())
    )

    cols = [
        "text",
        "creativity_scope",
        "reasoning",
        "constraint_ct",
        "domain_knowledge",
        "contextual_knowledge",
        "source",
        "lang",
        "group_id",
    ]
    df_train = (
        df.iloc[train_idx][cols]
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    df_test = (
        df.iloc[test_idx][cols]
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )

    for dim in TARGET_DIMENSIONS:
        df_train[dim] = df_train[dim].astype(np.float32)
        df_test[dim] = df_test[dim].astype(np.float32)

    write_parquet_with_schema(df_train, train_path, ROUTING_PARQUET_SCHEMA)
    write_parquet_with_schema(df_test, test_path, ROUTING_PARQUET_SCHEMA)

    verify_outputs(train_path, test_path, df_cal)
    return df_train, df_test


def verify_outputs(train_path: Path, test_path: Path, df_cal: pd.DataFrame) -> None:
    print("\n=== MANDATORY VERIFICATION GATES ===")
    tr_table = pq.read_table(train_path)
    te_table = pq.read_table(test_path)
    assert tr_table.schema.equals(ROUTING_PARQUET_SCHEMA), (
        f"Train schema mismatch: {tr_table.schema}"
    )
    assert te_table.schema.equals(ROUTING_PARQUET_SCHEMA), (
        f"Test schema mismatch: {te_table.schema}"
    )

    df_tr = tr_table.to_pandas()
    df_te = te_table.to_pandas()

    # 1. Non-null, clean raw prompts (no baked role markers), finite bounds [0.0, 1.0]
    for name, frame in (("train", df_tr), ("test", df_te)):
        assert not frame.isna().any().any(), f"Null values found in {name}"
        assert (frame["text"].str.len() >= 2).all(), f"Empty prompt in {name}"
        assert not frame["text"].str.contains(ROLE_MARKER_RE, regex=True).any(), (
            f"Role markers should not be baked into {name}; Dataset/proxy applies them at runtime"
        )
        for dim in TARGET_DIMENSIONS:
            vals = frame[dim].to_numpy()
            assert np.isfinite(vals).all(), f"Non-finite values in {name}.{dim}"
            assert (vals >= 0.0).all() and (vals <= 1.0).all(), (
                f"Out-of-range values in {name}.{dim}"
            )

    assert not df_cal.isna().any().any(), "Null values found in calibration"
    assert (df_cal["text"].str.len() >= 2).all(), "Empty prompt in calibration"
    assert not df_cal["text"].str.contains(ROLE_MARKER_RE, regex=True).any(), (
        "Role markers should not be baked into calibration"
    )
    assert df_cal["mixtral_score"].isin([1, 2, 3, 4, 5]).all(), (
        "Invalid mixtral_score values"
    )
    diff_vals = df_cal["empirical_difficulty"].to_numpy()
    assert (diff_vals >= 0.0).all() and (diff_vals <= 1.0).all(), (
        "Out-of-range empirical_difficulty"
    )

    # 2. Zero prompt overlap across train / test / calibration, and zero group_id overlap across train / test
    tr_hashes = {sha256_canonical(t) for t in df_tr["text"]}
    te_hashes = {sha256_canonical(t) for t in df_te["text"]}
    cal_hashes = {sha256_canonical(t) for t in df_cal["text"]}
    assert tr_hashes.isdisjoint(te_hashes), "Train/Test prompt overlap detected!"
    assert tr_hashes.isdisjoint(cal_hashes), (
        "Train/Calibration prompt overlap detected!"
    )
    assert te_hashes.isdisjoint(cal_hashes), "Test/Calibration prompt overlap detected!"

    tr_groups = set(df_tr["group_id"])
    te_groups = set(df_te["group_id"])
    assert tr_groups.isdisjoint(te_groups), "Train/Test group_id leakage detected!"

    # 3. Anti-collapse variance & tail coverage stats
    print(
        f"Sizes -> train: {len(df_tr):,} | test: {len(df_te):,} | calibration: {len(df_cal):,}"
    )
    print("\nTrain 5D Target Diagnostics:")
    print(
        f"  {'Dimension':<22} {'Min':>6} {'Mean':>6} {'Std':>6} {'p50':>6} {'p90':>6} {'<0.2':>7} {'>0.8':>7}"
    )
    low_var_dims: List[str] = []
    for dim in TARGET_DIMENSIONS:
        s = df_tr[dim].to_numpy()
        std_val = float(np.std(s))
        low_cnt = int((s < 0.2).sum())
        high_cnt = int((s > 0.8).sum())
        print(
            f"  {dim:<22} {s.min():6.3f} {s.mean():6.3f} {std_val:6.3f} "
            f"{np.percentile(s, 50):6.3f} {np.percentile(s, 90):6.3f} {low_cnt:7d} {high_cnt:7d}"
        )
        if std_val <= 0.12:
            low_var_dims.append(f"{dim} (std={std_val:.4f})")

    assert not low_var_dims, f"Variance gate failed (std <= 0.12): {low_var_dims}"

    print("\nTrain Source Distribution:")
    for src, cnt in df_tr["source"].value_counts().head(20).items():
        print(f"  {src:<28}: {cnt:,}")

    print("\nSample Stratified Rows (Train):")
    df_tmp = df_tr.copy()
    df_tmp["_comp"] = sum(STRAT_WEIGHTS[d] * df_tmp[d] for d in TARGET_DIMENSIONS)
    df_tmp = df_tmp.sort_values("_comp")
    sample_positions = [
        0,
        len(df_tmp) // 4,
        len(df_tmp) // 2,
        (3 * len(df_tmp)) // 4,
        len(df_tmp) - 1,
    ]
    for pos in sample_positions:
        row = df_tmp.iloc[pos]
        vec_str = ", ".join(f"{d}={row[d]:.3f}" for d in TARGET_DIMENSIONS)
        snippet = row["text"][:100].replace("\n", " ")
        print(f"  [{row['source']} | {row['lang']} | gid={row['group_id']}] {vec_str}")
        print(f"    {snippet!r}")

    print("\n[PASS] All Head 2 verification gates passed!")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare Head 2 (5D Complexity Routing) datasets."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "config.yaml",
        help="Path to configs/config.yaml",
    )
    parser.add_argument(
        "--batch-size", type=int, default=32, help="Max teacher inference batch size"
    )
    parser.add_argument(
        "--target-rows",
        type=int,
        default=28_000,
        help="Stratified train+test target row count",
    )
    parser.add_argument(
        "--cal-rows",
        type=int,
        default=8_000,
        help="Calibration set target row count (5k-10k)",
    )
    parser.add_argument(
        "--skip-cache",
        action="store_true",
        help="Re-run teacher inference ignoring cache",
    )
    return parser.parse_args()


def main() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args = parse_args()
    paths = load_paths_from_config(args.config)
    cache_dir = paths["train"].parent / "cache"
    score_cache_path = cache_dir / "raw_teacher_scores.parquet"
    legacy_score_cache = paths["train"].parent / "raw_teacher_scores_cache.parquet"

    active_score_cache = (
        score_cache_path
        if score_cache_path.exists()
        else (legacy_score_cache if legacy_score_cache.exists() else score_cache_path)
    )
    need_pool_collection = args.skip_cache or not active_score_cache.exists()

    df_cal, excluded_hashes = build_calibration_set(
        output_path=paths["calibration"],
        cache_dir=cache_dir,
        target_rows=args.cal_rows,
        seed=RANDOM_SEED,
        skip_cache=args.skip_cache,
        require_full_hashes=need_pool_collection,
    )

    if active_score_cache.exists() and not args.skip_cache:
        print(
            f"\n[Step 2/5 & 3/5] [cache hit] Skipping pool collection & teacher GPU scoring; using {active_score_cache}..."
        )
        df_scored = pd.read_parquet(active_score_cache)
    else:
        df_pool = collect_candidate_pool(
            excluded_hashes=excluded_hashes,
            cache_dir=cache_dir,
            seed=RANDOM_SEED,
            skip_cache=args.skip_cache,
        )
        df_scored = score_pool_with_teacher(
            df_pool=df_pool,
            cache_path=score_cache_path,
            batch_size=args.batch_size,
            skip_cache=args.skip_cache,
        )

    df_strat = stratify_uniform_5bins(
        df_scored=df_scored,
        target_rows=args.target_rows,
        seed=RANDOM_SEED,
    )
    build_and_verify_splits(
        df_strat=df_strat,
        df_cal=df_cal,
        train_path=paths["train"],
        test_path=paths["test"],
        seed=RANDOM_SEED,
    )


if __name__ == "__main__":
    main()
