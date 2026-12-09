import ast
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset
from tqdm import tqdm

# =============================================================================
# Configuration (26,000 target rows total)
# =============================================================================
SEED = 42
OUT_DIR = Path(__file__).resolve().parent
OUT_PARQUET = OUT_DIR / "pii_raw_combined.parquet"
OUT_LABEL_INVENTORY = OUT_DIR / "raw_label_inventory.json"

TARGET_COUNTS = {
    "nemotron_pii": 10_000,  # Natural English prose, forms, emails
    "maskara_indian_pii": 8_000,  # Indian PII (PAN/Aadhaar/Hinglish) + API keys + hard negatives
    "ai4privacy_openpii": 4_000,  # Multilingual / Indic (Devanagari + global scripts)
    "clean_negative_code": 2_000,  # O-only developer/code prompts
    "clean_negative_chat": 2_000,  # O-only general chat prompts
}

# Language quotas for the 4,000-row multilingual slice from ai4privacy
INDIC_LANGS = {"hi", "mr", "bn", "ta", "te", "ur", "gu", "pa"}
MAX_PER_INDIC_LANG = 1_500
MAX_PER_OTHER_LANG = 300

# Lightweight guard to avoid pulling accidental real PII into clean O-only negatives
NEG_PII_GUARD = re.compile(
    r"([a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+|"
    r"\bsk-[a-zA-Z0-9_-]{16,}\b|"
    r"\bAKIA[0-9A-Z]{16}\b|"
    r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b)"
)

PARQUET_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("source", pa.string()),
        ("language", pa.string()),
        ("text", pa.string()),
        (
            "spans",
            pa.list_(
                pa.struct(
                    [
                        ("start", pa.int32()),
                        ("end", pa.int32()),
                        ("label", pa.string()),
                    ]
                )
            ),
        ),
        ("num_spans", pa.int32()),
    ]
)


def text_hash(text: str) -> str:
    return hashlib.sha1(" ".join(text.split()).lower().encode("utf-8")).hexdigest()


def parse_and_validate_spans(
    text: str, raw_spans: Any
) -> tuple[list[dict[str, Any]], int]:
    """Parses raw span structures and drops only mathematically out-of-bounds spans."""
    if raw_spans is None:
        return [], 0

    if isinstance(raw_spans, str):
        raw_spans = raw_spans.strip()
        if not raw_spans:
            return [], 0
        try:
            raw_spans = json.loads(raw_spans)
        except json.JSONDecodeError:
            try:
                raw_spans = ast.literal_eval(raw_spans)
            except ValueError, SyntaxError:
                return [], 1

    if not isinstance(raw_spans, list):
        return [], 1

    valid_spans: list[dict[str, Any]] = []
    dropped = 0
    text_len = len(text)

    for item in raw_spans:
        if not isinstance(item, dict):
            dropped += 1
            continue
        start = item.get("start")
        end = item.get("end")
        label = item.get("label") or item.get("entity_group") or item.get("type")

        if (
            isinstance(start, int)
            and isinstance(end, int)
            and isinstance(label, str)
            and label.strip()
            and 0 <= start < end <= text_len
        ):
            valid_spans.append({"start": start, "end": end, "label": label.strip()})
        else:
            dropped += 1

    valid_spans.sort(key=lambda s: (s["start"], -(s["end"] - s["start"])))
    return valid_spans, dropped


def collect_nemotron(
    target: int, seen_hashes: set[str]
) -> tuple[list[dict[str, Any]], int]:
    print(f"\n[1/5] Streaming nvidia/Nemotron-PII (target={target})...")
    ds = load_dataset("nvidia/Nemotron-PII", split="train", streaming=True).shuffle(
        seed=SEED, buffer_size=5_000
    )
    rows, dropped_spans = [], 0
    pbar = tqdm(total=target, desc="nemotron_pii")

    for idx, ex in enumerate(ds):
        text = (ex.get("text") or "").strip()
        if len(text) < 10:
            continue
        h = text_hash(text)
        if h in seen_hashes:
            continue

        spans, dropped = parse_and_validate_spans(text, ex.get("spans"))
        dropped_spans += dropped
        seen_hashes.add(h)
        rows.append(
            {
                "id": f"nemotron_{ex.get('uid', idx)}",
                "source": "nemotron_pii",
                "language": f"en-{ex.get('locale', 'us')}",
                "text": text,
                "spans": spans,
                "num_spans": len(spans),
            }
        )
        pbar.update(1)
        if len(rows) >= target:
            break

    pbar.close()
    return rows, dropped_spans


def collect_maskara(
    target: int, seen_hashes: set[str]
) -> tuple[list[dict[str, Any]], int]:
    print(f"\n[2/5] Streaming somukandula/maskara-indian-pii-200k (target={target})...")
    ds = load_dataset(
        "somukandula/maskara-indian-pii-200k", split="train", streaming=True
    ).shuffle(seed=SEED, buffer_size=10_000)
    rows, dropped_spans = [], 0
    pbar = tqdm(total=target, desc="maskara_indian_pii")

    for idx, ex in enumerate(ds):
        text = (ex.get("text") or "").strip()
        if len(text) < 8:
            continue
        h = text_hash(text)
        if h in seen_hashes:
            continue

        raw_entities = ex.get("entities") if "entities" in ex else ex.get("spans")
        spans, dropped = parse_and_validate_spans(text, raw_entities)
        dropped_spans += dropped
        seen_hashes.add(h)
        rows.append(
            {
                "id": f"maskara_{ex.get('id', idx)}",
                "source": "maskara_indian_pii",
                "language": str(ex.get("language") or ex.get("locale") or "en-IN"),
                "text": text,
                "spans": spans,
                "num_spans": len(spans),
            }
        )
        pbar.update(1)
        if len(rows) >= target:
            break

    pbar.close()
    return rows, dropped_spans


def collect_ai4privacy_multilingual(
    target: int, seen_hashes: set[str]
) -> tuple[list[dict[str, Any]], int]:
    print(
        f"\n[3/5] Streaming ai4privacy/pii-masking-openpii-1.5m (target={target} non-English)..."
    )
    ds = load_dataset(
        "ai4privacy/pii-masking-openpii-1.5m", split="train", streaming=True
    ).shuffle(seed=SEED, buffer_size=5_000)

    rows, dropped_spans = [], 0
    lang_counts: Counter[str] = Counter()
    pbar = tqdm(total=target, desc="ai4privacy_openpii")

    for idx, ex in enumerate(ds):
        lang = str(ex.get("language") or "").lower().strip()
        if not lang or lang.startswith("en"):
            continue

        cap = MAX_PER_INDIC_LANG if lang in INDIC_LANGS else MAX_PER_OTHER_LANG
        if lang_counts[lang] >= cap:
            continue

        text = (ex.get("source_text") or ex.get("text") or "").strip()
        if len(text) < 10:
            continue
        h = text_hash(text)
        if h in seen_hashes:
            continue

        spans, dropped = parse_and_validate_spans(text, ex.get("privacy_mask"))
        dropped_spans += dropped
        if not spans:
            continue

        seen_hashes.add(h)
        lang_counts[lang] += 1
        rows.append(
            {
                "id": f"openpii_{idx}",
                "source": "ai4privacy_openpii",
                "language": lang,
                "text": text,
                "spans": spans,
                "num_spans": len(spans),
            }
        )
        pbar.update(1)
        if len(rows) >= target:
            break

    pbar.close()
    print(
        f"    Collected multilingual distribution: {dict(lang_counts.most_common(12))}"
    )
    return rows, dropped_spans


def collect_clean_code_negatives(
    target: int, seen_hashes: set[str]
) -> list[dict[str, Any]]:
    print(
        f"\n[4/5] Streaming sahil2801/CodeAlpaca-20k clean negatives (target={target})..."
    )
    ds = load_dataset(
        "sahil2801/CodeAlpaca-20k", split="train", streaming=True
    ).shuffle(seed=SEED, buffer_size=5_000)
    rows = []
    pbar = tqdm(total=target, desc="clean_negative_code")

    for idx, ex in enumerate(ds):
        inst = (ex.get("instruction") or "").strip()
        inp = (ex.get("input") or "").strip()
        text = f"{inst}\n{inp}".strip() if inp else inst
        if len(text) < 15 or len(text) > 1_500 or NEG_PII_GUARD.search(text):
            continue
        h = text_hash(text)
        if h in seen_hashes:
            continue

        seen_hashes.add(h)
        rows.append(
            {
                "id": f"neg_code_{idx}",
                "source": "clean_negative_code",
                "language": "en",
                "text": text,
                "spans": [],
                "num_spans": 0,
            }
        )
        pbar.update(1)
        if len(rows) >= target:
            break

    pbar.close()
    return rows


def collect_clean_chat_negatives(
    target: int, seen_hashes: set[str]
) -> list[dict[str, Any]]:
    print(
        f"\n[5/5] Streaming HuggingFaceH4/ultrachat_200k clean negatives (target={target})..."
    )
    ds = load_dataset(
        "HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True
    ).shuffle(seed=SEED, buffer_size=5_000)
    rows = []
    pbar = tqdm(total=target, desc="clean_negative_chat")

    for idx, ex in enumerate(ds):
        text = (ex.get("prompt") or "").strip()
        if not text and isinstance(ex.get("messages"), list) and ex["messages"]:
            text = (ex["messages"][0].get("content") or "").strip()
        if len(text) < 15 or len(text) > 1_500 or NEG_PII_GUARD.search(text):
            continue
        h = text_hash(text)
        if h in seen_hashes:
            continue

        seen_hashes.add(h)
        rows.append(
            {
                "id": f"neg_chat_{idx}",
                "source": "clean_negative_chat",
                "language": "en",
                "text": text,
                "spans": [],
                "num_spans": 0,
            }
        )
        pbar.update(1)
        if len(rows) >= target:
            break

    pbar.close()
    return rows


def main() -> None:
    seen_hashes: set[str] = set()
    all_rows: list[dict[str, Any]] = []
    dropped_report: dict[str, int] = {}

    nemotron_rows, dropped_report["nemotron_pii"] = collect_nemotron(
        TARGET_COUNTS["nemotron_pii"], seen_hashes
    )
    all_rows.extend(nemotron_rows)

    maskara_rows, dropped_report["maskara_indian_pii"] = collect_maskara(
        TARGET_COUNTS["maskara_indian_pii"], seen_hashes
    )
    all_rows.extend(maskara_rows)

    openpii_rows, dropped_report["ai4privacy_openpii"] = (
        collect_ai4privacy_multilingual(
            TARGET_COUNTS["ai4privacy_openpii"], seen_hashes
        )
    )
    all_rows.extend(openpii_rows)

    all_rows.extend(
        collect_clean_code_negatives(TARGET_COUNTS["clean_negative_code"], seen_hashes)
    )
    all_rows.extend(
        collect_clean_chat_negatives(TARGET_COUNTS["clean_negative_chat"], seen_hashes)
    )

    # Deterministic shuffle before saving
    rng = random.Random(SEED)
    rng.shuffle(all_rows)

    # Save unified Parquet in the exact directory of this script
    table = pa.Table.from_pylist(all_rows, schema=PARQUET_SCHEMA)
    pq.write_table(table, OUT_PARQUET, compression="zstd")

    # Build raw label inventory per source so you can design your manual label filter
    labels_by_source: dict[str, Counter[str]] = defaultdict(Counter)
    global_labels: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    empty_span_counts: Counter[str] = Counter()

    for row in all_rows:
        src = row["source"]
        source_counts[src] += 1
        if row["num_spans"] == 0:
            empty_span_counts[src] += 1
        for sp in row["spans"]:
            labels_by_source[src][sp["label"]] += 1
            global_labels[sp["label"]] += 1

    inventory = {
        "total_rows": len(all_rows),
        "rows_per_source": dict(source_counts),
        "zero_span_rows_per_source": dict(empty_span_counts),
        "dropped_invalid_spans": dropped_report,
        "unique_raw_labels_total": len(global_labels),
        "global_raw_label_counts": dict(global_labels.most_common()),
        "raw_labels_by_source": {
            src: dict(cnt.most_common()) for src, cnt in labels_by_source.items()
        },
    }

    with open(OUT_LABEL_INVENTORY, "w", encoding="utf-8") as f:
        json.dump(inventory, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print(
        f"Saved Parquet : {OUT_PARQUET} ({OUT_PARQUET.stat().st_size / (1024**2):.2f} MB)"
    )
    print(f"Saved Summary : {OUT_LABEL_INVENTORY}")
    print(f"Total Rows    : {len(all_rows):,}")
    print(f"Rows/Source   : {dict(source_counts)}")
    print(f"Zero-Span Rows: {dict(empty_span_counts)}")
    print(f"Dropped Spans : {dropped_report}")
    print(
        f"Unique Labels : {len(global_labels)} (Top 20: {global_labels.most_common(20)})"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()
