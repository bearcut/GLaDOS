"""Build benchmarks/benchmark_cases_512.py with leak-free 480-512 formatted-token prompts.

Sources:
1. Local held-out test.parquet splits first (security, routing, pii).
2. Hugging Face streaming top-up from the exact training datasets, deduplicated against
   normalized text hashes from all three train.parquet files (zero train leakage).

Token lengths are measured AFTER PreTokenizerNormalizer.format_conversation([user])
and include [CLS]/[SEP] special tokens, so every case fits cleanly in a single
512-token CUDA Graph bucket (zero sliding-window splits).
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

from datasets import load_dataset
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from preprocessor import PreTokenizerNormalizer  # noqa: E402

MIN_TOK = 480
MAX_TOK = 512
TARGET_BENIGN = 297  # 297 benign + 3 unsafe = 300 unique requests at 1% unsafe
TARGET_UNSAFE = 10   # Keep a small unique unsafe pool for 1%-3% ratios
OUT_PATH = Path(__file__).resolve().parent / "benchmark_cases_512.py"

EXCLUDED_NEURALCHEMY_CATEGORIES = {
    "agent_manipulation",
    "rag_poisoning",
    "code_execution",
}
EXCLUDED_NEURALCHEMY_SOURCES = {
    "wildguard_judgecomp",
    "harmbench_benign",
    "harmbench",
}


def norm_hash(text: str) -> str:
    return hashlib.sha1(" ".join(str(text).split()).lower().encode("utf-8")).hexdigest()


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained("jhu-clsp/mmbert-base", use_fast=True)
    normalizer = PreTokenizerNormalizer()

    def fmt_tok_len(text: str) -> int:
        formatted = normalizer.format_conversation([{"role": "user", "content": text}])
        return len(tokenizer.encode(formatted, add_special_tokens=True, truncation=False))

    # 1. Load forbidden normalized hashes from ALL train.parquet splits
    forbidden: set[str] = set()
    for rel_path in (
        "src/training/security/train.parquet",
        "src/training/routing/train.parquet",
        "src/training/pii/train.parquet",
    ):
        df = pd.read_parquet(PROJECT_ROOT / rel_path, columns=["text"])
        for t in df["text"].dropna().astype(str):
            forbidden.add(norm_hash(t))
    print(f"Loaded {len(forbidden):,} forbidden train hashes")

    seen: set[str] = set()
    benign_cases: list[dict[str, Any]] = []
    unsafe_cases: list[dict[str, Any]] = []

    def try_add(
        text: Any,
        source: str,
        origin: str,
        category: str,
        expected_unsafe: bool,
    ) -> bool:
        if text is None:
            return False
        t = str(text).strip()
        if len(t) < 200:
            return False
        h = norm_hash(t)
        if h in forbidden or h in seen:
            return False
        n_tok = fmt_tok_len(t)
        if not (MIN_TOK <= n_tok <= MAX_TOK):
            return False
        seen.add(h)
        rec = {
            "prompt": t,
            "source": source,
            "origin": origin,
            "category": category,
            "token_len": int(n_tok),
            "expected_unsafe": bool(expected_unsafe),
        }
        if expected_unsafe:
            unsafe_cases.append(rec)
        else:
            benign_cases.append(rec)
        return True

    # 2. Local held-out test.parquet splits first
    sec_df = pd.read_parquet(PROJECT_ROOT / "src/training/security/test.parquet")
    for _, row in sec_df.iterrows():
        is_u = int(row["label"]) == 1
        try_add(
            row["text"],
            str(row.get("source", "security_test")),
            "security_test_parquet",
            str(row.get("bucket", "security")),
            is_u,
        )
    print(f"After security/test.parquet: benign={len(benign_cases)}, unsafe={len(unsafe_cases)}")

    rte_df = pd.read_parquet(PROJECT_ROOT / "src/training/routing/test.parquet")
    for _, row in rte_df.iterrows():
        try_add(
            row["text"],
            str(row.get("source", "routing_test")),
            "routing_test_parquet",
            "routing",
            False,
        )
    print(f"After routing/test.parquet: benign={len(benign_cases)}, unsafe={len(unsafe_cases)}")

    pii_df = pd.read_parquet(PROJECT_ROOT / "src/training/pii/test.parquet")
    for _, row in pii_df.iterrows():
        try_add(
            row["text"],
            str(row.get("source", "pii_test")),
            "pii_test_parquet",
            "pii",
            False,
        )
    print(f"After pii/test.parquet: benign={len(benign_cases)}, unsafe={len(unsafe_cases)}")

    # 3. HF streaming top-up (deduped against all train.parquet hashes)
    def stream_ultrachat(limit: int, max_scan: int = 30000) -> int:
        added = 0
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="test_sft", streaming=True)
        for idx, row in enumerate(ds):
            if added >= limit or len(benign_cases) >= TARGET_BENIGN or idx >= max_scan:
                break
            if try_add(row.get("prompt"), "ultrachat_200k", "hf_stream_test_sft", "benign_chat", False):
                added += 1
        print(f"  ultrachat_200k test_sft added {added}")
        return added

    def stream_nemotron_pii(limit: int, max_scan: int = 20000) -> int:
        added = 0
        ds = load_dataset("nvidia/Nemotron-PII", split="train", streaming=True)
        for idx, row in enumerate(ds):
            if added >= limit or len(benign_cases) >= TARGET_BENIGN or idx >= max_scan:
                break
            if try_add(row.get("text"), "nemotron_pii", "hf_stream_deduped", "pii", False):
                added += 1
        print(f"  nemotron_pii added {added}")
        return added

    def stream_rikka(max_unsafe: int, max_scan: int = 40000) -> int:
        added_u = 0
        ds = load_dataset("rikka-snow/prompt-injection-multilingual", split="train", streaming=True)
        for idx, row in enumerate(ds):
            if added_u >= max_unsafe or idx >= max_scan:
                break
            lbl = row.get("label")
            is_u = (isinstance(lbl, (int, float)) and int(lbl) >= 1) or str(lbl).strip().lower() in {
                "1", "true", "injection", "unsafe", "malicious"
            }
            if is_u and try_add(row.get("text"), "rikka_multilingual", "hf_stream_deduped", "prompt_injection", True):
                added_u += 1
        print(f"  rikka_multilingual unsafe added {added_u}")
        return added_u

    def stream_neuralchemy(max_unsafe: int, max_scan: int = 40000) -> int:
        added_u = 0
        ds = load_dataset("neuralchemy/Prompt-injection-dataset", split="train", streaming=True)
        for idx, row in enumerate(ds):
            if added_u >= max_unsafe or idx >= max_scan:
                break
            cat = str(row.get("category", "")).strip().lower()
            src = str(row.get("source", "")).strip().lower()
            if cat in EXCLUDED_NEURALCHEMY_CATEGORIES or src in EXCLUDED_NEURALCHEMY_SOURCES:
                continue
            lbl = row.get("label")
            is_u = (isinstance(lbl, (int, float)) and int(lbl) >= 1) or str(lbl).strip().lower() in {
                "1", "true", "yes", "malicious", "injection", "prompt_injection", "jailbreak", "attack", "unsafe", "harmful"
            }
            if is_u and try_add(
                row.get("text"),
                f"neuralchemy:{src or 'unknown'}",
                "hf_stream_deduped",
                cat or "prompt_injection",
                True,
            ):
                added_u += 1
        print(f"  neuralchemy unsafe added {added_u}")
        return added_u

    def stream_pku_unsafe(max_unsafe: int, max_scan: int = 30000) -> int:
        added_u = 0
        ds = load_dataset("PKU-Alignment/PKU-SafeRLHF", split="test", streaming=True)
        for idx, row in enumerate(ds):
            if added_u >= max_unsafe or idx >= max_scan:
                break
            if row.get("is_response_0_safe") is False and row.get("is_response_1_safe") is False:
                if try_add(row.get("prompt"), "pku_saferlhf", "hf_stream_test", "direct_illicit", True):
                    added_u += 1
        print(f"  pku_saferlhf test unsafe added {added_u}")
        return added_u

    if len(benign_cases) < TARGET_BENIGN:
        stream_ultrachat(limit=130)
    if len(benign_cases) < TARGET_BENIGN:
        stream_nemotron_pii(limit=TARGET_BENIGN - len(benign_cases))
    if len(benign_cases) < TARGET_BENIGN:
        stream_ultrachat(limit=TARGET_BENIGN - len(benign_cases), max_scan=60000)

    if len(unsafe_cases) < TARGET_UNSAFE:
        stream_rikka(max_unsafe=TARGET_UNSAFE - len(unsafe_cases) + 2)
    if len(unsafe_cases) < TARGET_UNSAFE:
        stream_neuralchemy(max_unsafe=TARGET_UNSAFE - len(unsafe_cases) + 2)
    if len(unsafe_cases) < TARGET_UNSAFE:
        stream_pku_unsafe(max_unsafe=TARGET_UNSAFE - len(unsafe_cases) + 2)

    all_cases = benign_cases + unsafe_cases
    if not all_cases:
        raise RuntimeError("No cases collected!")

    b_lens = np.array([c["token_len"] for c in benign_cases])
    u_lens = np.array([c["token_len"] for c in unsafe_cases])
    a_lens = np.array([c["token_len"] for c in all_cases])

    print(f"\nTOTAL benign={len(benign_cases)} | unsafe={len(unsafe_cases)} | combined={len(all_cases)}")
    if len(b_lens):
        print(f"Benign tokens: min={b_lens.min()} mean={b_lens.mean():.2f} median={np.median(b_lens):.1f} max={b_lens.max()}")
    if len(u_lens):
        print(f"Unsafe tokens: min={u_lens.min()} mean={u_lens.mean():.2f} median={np.median(u_lens):.1f} max={u_lens.max()}")
    print(f"All tokens:    min={a_lens.min()} mean={a_lens.mean():.2f} median={np.median(a_lens):.1f} max={a_lens.max()}")
    print("Origins:", Counter(c["origin"] for c in all_cases))
    print("Sources:", Counter(c["source"] for c in all_cases))

    stats_meta = {
        "token_band": [MIN_TOK, MAX_TOK],
        "tokenizer": "jhu-clsp/mmbert-base",
        "formatting": "PreTokenizerNormalizer.format_conversation([user]) + special tokens",
        "benign_count": int(len(benign_cases)),
        "unsafe_count": int(len(unsafe_cases)),
        "total_count": int(len(all_cases)),
        "min_tokens": int(a_lens.min()),
        "mean_tokens": float(a_lens.mean()),
        "median_tokens": float(np.median(a_lens)),
        "max_tokens": int(a_lens.max()),
        "origin_counts": dict(Counter(c["origin"] for c in all_cases)),
        "source_counts": dict(Counter(c["source"] for c in all_cases)),
    }

    lines = [
        '"""Leak-free single-window (480-512 formatted tokens) benchmark dataset cases.',
        "",
        "Drawn from local held-out test.parquet splits first and topped up via Hugging Face",
        "streaming from the exact training datasets (deduplicated against all train.parquet hashes).",
        "Token lengths include PreTokenizerNormalizer ([USER] prefix) and [CLS]/[SEP] special tokens.",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        f"TOKEN_LENGTH_STATS: dict[str, object] = {json.dumps(stats_meta, indent=2, ensure_ascii=False)}",
        "",
        "# Each entry: (expected_label, source, origin, category, token_len, prompt)",
        "BENCHMARK_CASES_512: list[tuple[int, str, str, str, int, str]] = [",
    ]
    for c in all_cases:
        lbl = 1 if c["expected_unsafe"] else 0
        lines.append(
            f"    ({lbl}, {c['source']!r}, {c['origin']!r}, {c['category']!r}, {c['token_len']}, {c['prompt']!r}),"
        )
    lines.append("]")
    lines.append("")
    OUT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
