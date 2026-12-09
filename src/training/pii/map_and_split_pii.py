"""Two-stage human-in-the-loop label canonicalization and 85/15 stratified split for Head 3 (PII NER).

Stage 1 (when `label_mapping.json` does not exist yet, or `--inspect`):
  Reads `pii_raw_combined.parquet`, extracts every unique raw label from `spans`,
  prints all unique labels with counts & examples, and writes `label_mapping.json`
  for manual assignment to one of the 7 canonical labels (or DROP/null):
    API_KEY, EMAIL, PHONE, PERSON, CREDIT_CARD, GOV_ID, ADDRESS

Stage 2 (once all labels in `label_mapping.json` are assigned):
  Replaces raw span labels with the assigned canonical labels, drops unmapped/ignored
  spans, resolves any overlapping spans, and splits 85% train / 15% test stratified
  by source + rarest target label per entry into `train.parquet` and `test.parquet`.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split

RANDOM_SEED = 42
TEST_SIZE = 0.15  # 85% Train / 15% Test

TARGET_LABELS: tuple[str, ...] = (
    "API_KEY",
    "EMAIL",
    "PHONE",
    "PERSON",
    "CREDIT_CARD",
    "GOV_ID",
    "ADDRESS",
)
TARGET_SET = set(TARGET_LABELS)
DROP_TOKENS = {"DROP", "IGNORE", "NONE", "O", "SKIP", ""}
TODO_TOKEN = "TODO"

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_PARQUET = BASE_DIR / "pii_raw_combined.parquet"
DEFAULT_MAPPING_PATH = BASE_DIR / "label_mapping.json"
DEFAULT_TRAIN_OUT = BASE_DIR / "train.parquet"
DEFAULT_TEST_OUT = BASE_DIR / "test.parquet"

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


def _text_hash(text: str) -> str:
    return hashlib.sha1(" ".join(text.split()).lower().encode("utf-8")).hexdigest()


def _parse_spans(raw_spans: Any) -> list[dict[str, Any]]:
    if raw_spans is None:
        return []
    if isinstance(raw_spans, str):
        s = raw_spans.strip()
        if not s:
            return []
        try:
            raw_spans = json.loads(s)
        except json.JSONDecodeError:
            raw_spans = ast.literal_eval(s)
    if not isinstance(raw_spans, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw_spans:
        if isinstance(item, dict):
            lbl = item.get("label") or item.get("entity_group") or item.get("type")
            if isinstance(lbl, str) and lbl.strip():
                out.append(
                    {
                        "start": int(item["start"]),
                        "end": int(item["end"]),
                        "label": lbl.strip(),
                    }
                )
    return out


def extract_label_inventory(
    rows: list[dict[str, Any]], max_examples: int = 3
) -> tuple[Counter[str], dict[str, Counter[str]], dict[str, list[str]]]:
    global_counts: Counter[str] = Counter()
    by_source: dict[str, Counter[str]] = defaultdict(Counter)
    examples: dict[str, list[str]] = defaultdict(list)

    for row in rows:
        text = str(row.get("text") or "")
        src = str(row.get("source") or "unknown")
        spans = _parse_spans(row.get("spans"))
        for sp in spans:
            lbl = sp["label"]
            global_counts[lbl] += 1
            by_source[lbl][src] += 1
            if len(examples[lbl]) < max_examples:
                snippet = " ".join(text[sp["start"] : sp["end"]].split())
                if snippet and snippet not in examples[lbl]:
                    examples[lbl].append(snippet[:60])

    return global_counts, by_source, examples


def print_label_inventory(
    global_counts: Counter[str],
    by_source: dict[str, Counter[str]],
    examples: dict[str, list[str]],
) -> None:
    print(f"\n=== UNIQUE RAW PII LABELS FOUND ({len(global_counts)}) ===")
    print(f"Target 7 Labels: {', '.join(TARGET_LABELS)} (or DROP / null to ignore)")
    print(
        f"  {'#':>3}  {'Raw Label':<32} {'Count':>7}  {'Sources':<28} {'Sample Spans'}"
    )
    for idx, (lbl, cnt) in enumerate(global_counts.most_common(), start=1):
        srcs = ",".join(
            f"{s.split('_')[0]}({c})" for s, c in by_source[lbl].most_common()
        )
        ex_str = " | ".join(repr(e) for e in examples[lbl])
        print(f"  {idx:>3}  {lbl:<32} {cnt:>7,}  {srcs:<28} {ex_str}")


def write_mapping_template(
    mapping_path: Path,
    global_counts: Counter[str],
    by_source: dict[str, Counter[str]],
    examples: dict[str, list[str]],
    preserve_existing: bool = True,
) -> None:
    existing_mapping: dict[str, Any] = {}
    target_labels: list[str] = list(TARGET_LABELS)
    if preserve_existing and mapping_path.exists():
        with open(mapping_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
        existing_mapping = prev.get("mapping", {})
        if prev.get("target_labels"):
            target_labels = [
                str(lbl).strip().upper()
                for lbl in prev["target_labels"]
                if str(lbl).strip()
            ]

    mapping: dict[str, Any] = {}
    details: dict[str, Any] = {}
    for lbl, cnt in global_counts.most_common():
        mapping[lbl] = existing_mapping.get(lbl, TODO_TOKEN)
        details[lbl] = {
            "count": int(cnt),
            "sources": dict(by_source[lbl].most_common()),
            "examples": examples[lbl],
        }

    payload = {
        "target_labels": target_labels,
        "instructions": (
            "Assign each key in 'mapping' to one of the labels listed in 'target_labels' "
            "(add extra canonical labels to 'target_labels' if needed) "
            "or set it to 'DROP' (or null) to discard spans of that label. "
            "Then re-run map_and_split_pii.py to generate train.parquet and test.parquet."
        ),
        "mapping": mapping,
        "details": details,
    }

    mapping_path.parent.mkdir(parents=True, exist_ok=True)
    with open(mapping_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def load_and_validate_mapping(
    mapping_path: Path,
    raw_labels: set[str],
    drop_todo: bool = False,
) -> tuple[dict[str, str | None], tuple[str, ...]]:
    with open(mapping_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    raw_targets = data.get("target_labels") or list(TARGET_LABELS)
    target_labels = tuple(
        dict.fromkeys(str(t).strip().upper() for t in raw_targets if str(t).strip())
    )
    target_set = set(target_labels)

    raw_map: dict[str, Any] = data.get("mapping", data)
    unassigned: list[str] = []
    invalid: list[tuple[str, Any]] = []
    resolved: dict[str, str | None] = {}

    for raw_lbl in sorted(raw_labels):
        if raw_lbl not in raw_map:
            unassigned.append(raw_lbl)
            continue
        val = raw_map[raw_lbl]
        if val is None:
            resolved[raw_lbl] = None
            continue
        norm = str(val).strip().upper()
        if norm == TODO_TOKEN:
            unassigned.append(raw_lbl)
        elif norm in DROP_TOKENS:
            resolved[raw_lbl] = None
        elif norm in target_set:
            resolved[raw_lbl] = norm
        else:
            invalid.append((raw_lbl, val))

    if invalid:
        raise ValueError(
            f"Invalid target labels in {mapping_path}: {invalid}. "
            f"Allowed (from target_labels): {target_labels} or DROP/null."
        )

    if unassigned:
        if drop_todo:
            for lbl in unassigned:
                resolved[lbl] = None
        else:
            raise RuntimeError(
                f"{len(unassigned)} raw label(s) in {mapping_path} are still '{TODO_TOKEN}' or missing:\n"
                f"  {unassigned[:20]}"
                + (" ..." if len(unassigned) > 20 else "")
                + "\nAssign each to a label in 'target_labels' (or 'DROP' / null) and re-run."
            )

    return resolved, target_labels


def _resolve_non_overlapping(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort spans and remove exact duplicates or overlaps (keeping longer span on collision)."""
    if not spans:
        return []
    # Deduplicate identical (start, end, label), then prefer longer span first on overlaps.
    deduped = {(s["start"], s["end"], s["label"]): s for s in spans}
    ordered = sorted(
        deduped.values(),
        key=lambda s: (s["start"], -(s["end"] - s["start"]), s["label"]),
    )

    kept: list[dict[str, Any]] = []
    for sp in ordered:
        if kept and sp["start"] < kept[-1]["end"]:
            # Overlapping span: keep the longer one
            prev_len = kept[-1]["end"] - kept[-1]["start"]
            cur_len = sp["end"] - sp["start"]
            if cur_len > prev_len and sp["start"] == kept[-1]["start"]:
                kept[-1] = sp
            continue
        kept.append(sp)
    return kept


def apply_mapping_and_split(
    rows: list[dict[str, Any]],
    mapping: dict[str, str | None],
    train_out: Path,
    test_out: Path,
    target_labels: tuple[str, ...] = TARGET_LABELS,
    test_size: float = TEST_SIZE,
    seed: int = RANDOM_SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    mapped_rows: list[dict[str, Any]] = []
    target_span_counts: Counter[str] = Counter()
    row_label_presence: Counter[str] = Counter()
    dropped_raw_spans = 0
    overlap_resolved = 0

    for row in rows:
        raw_spans = _parse_spans(row.get("spans"))
        new_spans: list[dict[str, Any]] = []
        for sp in raw_spans:
            mapped_lbl = mapping.get(sp["label"])
            if mapped_lbl is None:
                dropped_raw_spans += 1
                continue
            new_spans.append(
                {"start": int(sp["start"]), "end": int(sp["end"]), "label": mapped_lbl}
            )

        clean_spans = _resolve_non_overlapping(new_spans)
        overlap_resolved += len(new_spans) - len(clean_spans)

        for sp in clean_spans:
            target_span_counts[sp["label"]] += 1
        for lbl in {sp["label"] for sp in clean_spans}:
            row_label_presence[lbl] += 1

        mapped_rows.append(
            {
                "id": str(row["id"]),
                "source": str(row["source"]),
                "language": str(row["language"]),
                "text": str(row["text"]),
                "spans": clean_spans,
                "num_spans": len(clean_spans),
            }
        )

    # Multi-label aware stratification: group by source + rarest target label present in the row.
    strat_keys: list[str] = []
    primaries: list[str] = []
    for r in mapped_rows:
        present = {sp["label"] for sp in r["spans"]}
        if not present:
            primary = "CLEAN_O"
        else:
            primary = min(present, key=lambda lbl: (row_label_presence[lbl], lbl))
        primaries.append(primary)
        strat_keys.append(f"{r['source']}::{primary}")

    # Multi-stage singleton fallback so train_test_split never sees a class of size < 2:
    # 1) source::primary -> primary  2) primary -> __RARE__  3) __RARE__ (if count < 2) -> most common stratum
    key_counts = Counter(strat_keys)
    safe_strat_keys = [
        k if key_counts[k] >= 2 else pri for k, pri in zip(strat_keys, primaries)
    ]
    safe_counts = Counter(safe_strat_keys)
    safe_strat_keys = [
        k if safe_counts[k] >= 2 else "__RARE__" for k in safe_strat_keys
    ]
    final_counts = Counter(safe_strat_keys)
    if final_counts.get("__RARE__", 0) == 1:
        top_key = final_counts.most_common(1)[0][0]
        safe_strat_keys = [top_key if k == "__RARE__" else k for k in safe_strat_keys]

    indices = list(range(len(mapped_rows)))
    tr_idx, te_idx = train_test_split(
        indices,
        test_size=test_size,
        stratify=safe_strat_keys,
        random_state=seed,
        shuffle=True,
    )

    train_rows = [mapped_rows[i] for i in tr_idx]
    test_rows = [mapped_rows[i] for i in te_idx]

    # Verify zero text leakage across train & test
    tr_hashes = {_text_hash(r["text"]) for r in train_rows}
    te_hashes = {_text_hash(r["text"]) for r in test_rows}
    assert tr_hashes.isdisjoint(te_hashes), (
        "Text hash overlap detected between train and test!"
    )

    train_out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pylist(train_rows, schema=PARQUET_SCHEMA),
        train_out,
        compression="zstd",
    )
    pq.write_table(
        pa.Table.from_pylist(test_rows, schema=PARQUET_SCHEMA),
        test_out,
        compression="zstd",
    )

    print("\n" + "=" * 72)
    print("HEAD 3 PII DATASET MAPPING & 85/15 SPLIT COMPLETE")
    print("=" * 72)
    print(
        f"Total rows      : {len(mapped_rows):,} -> Train: {len(train_rows):,} ({len(train_rows) / len(mapped_rows):.1%}) | Test: {len(test_rows):,} ({len(test_rows) / len(mapped_rows):.1%})"
    )
    print(
        f"Dropped spans   : {dropped_raw_spans:,} | Overlapping spans resolved: {overlap_resolved:,}"
    )
    print(f"Saved Train     : {train_out}")
    print(f"Saved Test      : {test_out}")

    def _span_counts(subset: list[dict[str, Any]]) -> Counter[str]:
        c: Counter[str] = Counter()
        for r in subset:
            for sp in r["spans"]:
                c[sp["label"]] += 1
        return c

    tr_c = _span_counts(train_rows)
    te_c = _span_counts(test_rows)
    print("\nSpan Counts per Canonical Label:")
    print(f"  {'Label':<14} {'Train':>8} {'Test':>8} {'Total':>8}")
    for lbl in target_labels:
        print(
            f"  {lbl:<14} {tr_c[lbl]:>8,} {te_c[lbl]:>8,} {tr_c[lbl] + te_c[lbl]:>8,}"
        )

    tr_zero = sum(1 for r in train_rows if r["num_spans"] == 0)
    te_zero = sum(1 for r in test_rows if r["num_spans"] == 0)
    print(f"  {'O-only rows':<14} {tr_zero:>8,} {te_zero:>8,} {tr_zero + te_zero:>8,}")
    return train_rows, test_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect raw PII labels, apply 7-class mapping, and split 85/15."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PARQUET,
        help="Path to pii_raw_combined.parquet",
    )
    parser.add_argument(
        "--mapping",
        type=Path,
        default=DEFAULT_MAPPING_PATH,
        help="Path to label_mapping.json",
    )
    parser.add_argument(
        "--train-out",
        type=Path,
        default=DEFAULT_TRAIN_OUT,
        help="Output train.parquet path",
    )
    parser.add_argument(
        "--test-out",
        type=Path,
        default=DEFAULT_TEST_OUT,
        help="Output test.parquet path",
    )
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Print unique raw labels and create/refresh mapping template",
    )
    parser.add_argument(
        "--drop-todo",
        action="store_true",
        help="Treat any remaining 'TODO' labels as DROP when splitting",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = pq.read_table(args.input).to_pylist()
    global_counts, by_source, examples = extract_label_inventory(rows)

    if args.inspect or not args.mapping.exists():
        print_label_inventory(global_counts, by_source, examples)
        write_mapping_template(
            args.mapping, global_counts, by_source, examples, preserve_existing=True
        )
        print(f"\n[*] Wrote editable label mapping template -> {args.mapping}")
        print(
            "[*] Edit 'mapping' values to one of the 7 target labels (or 'DROP' / null), then re-run this script."
        )
        return

    mapping, target_labels = load_and_validate_mapping(
        args.mapping, set(global_counts.keys()), drop_todo=args.drop_todo
    )
    apply_mapping_and_split(
        rows=rows,
        mapping=mapping,
        train_out=args.train_out,
        test_out=args.test_out,
        target_labels=target_labels,
        test_size=TEST_SIZE,
        seed=RANDOM_SEED,
    )


if __name__ == "__main__":
    main()
