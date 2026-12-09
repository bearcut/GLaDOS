"""PyTorch Dataset, dynamic collator, and split helpers for Head 1 (Security) & multi-task training."""

import ast
from collections import Counter
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from torch.utils.data import Dataset

from models.pii_ner_head import (
    PII_BIO_LABELS,
    PII_ENTITY_TYPES,
    PII_IO_LABEL2ID,
    PII_IO_LABELS,
    PII_LABEL2ID,
)
from preprocessor import PreTokenizerNormalizer


class MultiTaskSecurityDataset(Dataset):
    """
    Dataset for text security training that keeps multi-task label fields
    ready for Head 2 (routing) and Head 3 (PII) via ignore_index = -100.
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        normalizer: PreTokenizerNormalizer | None = None,
        wrap_user_role: bool = True,
    ):
        raw_texts = dataframe["text"].astype(str).tolist()

        # Pre-normalize once at dataset creation so DataLoader workers stay fast.
        if normalizer is not None:
            if wrap_user_role:
                self.texts = [
                    normalizer.format_conversation([{"role": "user", "content": text}])
                    for text in raw_texts
                ]
            else:
                self.texts = [normalizer.normalize_text(text) for text in raw_texts]
        elif wrap_user_role:
            self.texts = [f"[USER] {text}" for text in raw_texts]
        else:
            self.texts = raw_texts

        self.labels_sec = dataframe["label"].astype(int).tolist()
        self.sources = (
            dataframe["source"].astype(str).tolist()
            if "source" in dataframe.columns
            else ["unknown"] * len(self.texts)
        )
        if "bucket" in dataframe.columns:
            self.buckets = dataframe["bucket"].astype(str).tolist()
        else:
            self.buckets = [
                "benign" if y == 0 else "prompt_injection" for y in self.labels_sec
            ]

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, str | int]:
        return {
            "text": self.texts[idx],
            "label_sec": self.labels_sec[idx],
            # Inactive heads use -100 so CrossEntropyLoss(ignore_index=-100) skips them.
            "label_route": -100,
            "source": self.sources[idx],
            "bucket": self.buckets[idx],
        }


class MultiTaskCollator:
    """Dynamically pads each batch to its longest sequence (capped at max_length)."""

    def __init__(self, tokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(
        self, batch: list[dict[str, str | int]]
    ) -> dict[str, torch.Tensor | list[str]]:
        texts = [item["text"] for item in batch]
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "label_sec": torch.tensor(
                [item["label_sec"] for item in batch], dtype=torch.long
            ),
            "label_route": torch.tensor(
                [item["label_route"] for item in batch], dtype=torch.long
            ),
            "sources": [str(item["source"]) for item in batch],
            "buckets": [str(item["bucket"]) for item in batch],
        }


def load_security_splits(
    train_path: str | Path,
    test_path: str | Path,
    val_split: float = 0.1,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load train.parquet and test.parquet, carving a stratified validation split
    from train.parquet so test.parquet stays strictly held out until final eval.
    """
    train_full_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)

    if val_split <= 0.0:
        return (
            train_full_df.reset_index(drop=True),
            test_df.iloc[0:0].copy(),
            test_df.reset_index(drop=True),
        )

    if "source" in train_full_df.columns:
        stratify_key = (
            train_full_df["source"].astype(str)
            + "_"
            + train_full_df["label"].astype(str)
        )
    else:
        stratify_key = train_full_df["label"].astype(str)

    train_df, val_df = train_test_split(
        train_full_df,
        test_size=val_split,
        stratify=stratify_key,
        random_state=seed,
        shuffle=True,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


ROUTING_DIMENSIONS: tuple[str, ...] = (
    "creativity_scope",
    "reasoning",
    "constraint_ct",
    "domain_knowledge",
    "contextual_knowledge",
)


def _normalize_texts(
    raw_texts: list[str],
    normalizer: PreTokenizerNormalizer | None,
    wrap_user_role: bool,
) -> list[str]:
    if normalizer is not None:
        if wrap_user_role:
            return [
                normalizer.format_conversation([{"role": "user", "content": t}])
                for t in raw_texts
            ]
        return [normalizer.normalize_text(t) for t in raw_texts]
    if wrap_user_role:
        return [f"[USER] {t}" for t in raw_texts]
    return raw_texts


class RoutingDataset(Dataset):
    """Dataset for Head 2 (5D continuous complexity regression in [0.0, 1.0]^5)."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        dimensions: tuple[str, ...] = ROUTING_DIMENSIONS,
        normalizer: PreTokenizerNormalizer | None = None,
        wrap_user_role: bool = True,
    ):
        raw_texts = dataframe["text"].astype(str).tolist()
        self.texts = _normalize_texts(
            raw_texts, normalizer=normalizer, wrap_user_role=wrap_user_role
        )
        self.dimensions = tuple(dimensions)
        self.targets = dataframe[list(self.dimensions)].to_numpy(dtype=np.float32)
        self.sources = (
            dataframe["source"].astype(str).tolist()
            if "source" in dataframe.columns
            else ["unknown"] * len(self.texts)
        )

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, str | np.ndarray]:
        return {
            "text": self.texts[idx],
            "target_route": self.targets[idx],
            "source": self.sources[idx],
        }


class RoutingCollator:
    """Dynamically pads each batch to its longest sequence (capped at max_length)."""

    def __init__(self, tokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(
        self, batch: list[dict[str, str | np.ndarray]]
    ) -> dict[str, torch.Tensor | list[str]]:
        texts = [str(item["text"]) for item in batch]
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        targets = torch.from_numpy(
            np.stack([item["target_route"] for item in batch]).astype(np.float32)
        )
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "target_route": targets,
            "sources": [str(item["source"]) for item in batch],
        }


def load_routing_splits(
    train_path: str | Path,
    test_path: str | Path,
    val_split: float = 0.1,
    seed: int = 42,
    dimensions: tuple[str, ...] = ROUTING_DIMENSIONS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load Head 2 train.parquet and test.parquet, carving a group-aware,
    difficulty-stratified validation split from train.parquet.
    """
    train_full_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)

    if val_split <= 0.0:
        return (
            train_full_df.reset_index(drop=True),
            test_df.iloc[0:0].copy(),
            test_df.reset_index(drop=True),
        )

    mean_score = train_full_df[list(dimensions)].to_numpy(dtype=np.float32).mean(axis=1)
    diff_bins = pd.qcut(mean_score, q=5, labels=False, duplicates="drop").astype(int)

    if "group_id" in train_full_df.columns:
        n_splits = max(2, round(1.0 / val_split))
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        tr_idx, val_idx = next(
            sgkf.split(train_full_df, diff_bins, train_full_df["group_id"].astype(str))
        )
        train_df = train_full_df.iloc[tr_idx]
        val_df = train_full_df.iloc[val_idx]
    else:
        train_df, val_df = train_test_split(
            train_full_df,
            test_size=val_split,
            stratify=diff_bins,
            random_state=seed,
            shuffle=True,
        )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def _parse_pii_spans(raw_spans: Any) -> list[dict[str, Any]]:
    if raw_spans is None:
        return []
    if isinstance(raw_spans, np.ndarray):
        raw_spans = raw_spans.tolist()
    elif isinstance(raw_spans, str):
        s = raw_spans.strip()
        if not s:
            return []
        try:
            raw_spans = json.loads(s)
        except json.JSONDecodeError:
            raw_spans = ast.literal_eval(s)
    if not isinstance(raw_spans, (list, tuple)):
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


def resolve_overlapping_spans(
    spans: list[dict[str, Any]],
    text: str,
    shift: int = 0,
    allowed_labels: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Shift spans by prefix offset, trim whitespace boundaries, and resolve overlaps (earlier/longer wins)."""
    if not spans:
        return []

    text_len = len(text)
    cleaned: list[dict[str, Any]] = []
    for sp in spans:
        lbl = str(sp["label"]).strip()
        if allowed_labels is not None and lbl not in allowed_labels:
            continue
        start = max(0, min(text_len, int(sp["start"]) + shift))
        end = max(0, min(text_len, int(sp["end"]) + shift))
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start < end:
            cleaned.append({"start": start, "end": end, "label": lbl})

    if not cleaned:
        return []

    deduped = {(sp["start"], sp["end"], sp["label"]): sp for sp in cleaned}
    ordered = sorted(
        deduped.values(),
        key=lambda sp: (sp["start"], -(sp["end"] - sp["start"]), sp["label"]),
    )

    kept: list[dict[str, Any]] = []
    for sp in ordered:
        if kept and sp["start"] < kept[-1]["end"]:
            continue
        kept.append(sp)
    return kept


def align_spans_to_labels(
    text: str,
    offset_mapping: list[tuple[int, int]],
    spans: list[dict[str, Any]],
    label2id: dict[str, int] = PII_IO_LABEL2ID,
    scheme: str = "io",
) -> list[int]:
    """
    Align character spans onto subword offsets using IO (`O`, `I-<TYPE>`) or BIO (`O`, `B-`, `I-`).

    Handles Gemma-2 SentencePiece spacing by trimming leading/trailing whitespace inside
    each token slice before overlap detection. Special tokens (0, 0) receive -100.
    """
    norm_scheme = scheme.strip().lower()
    if norm_scheme not in {"io", "bio"}:
        raise ValueError(f"Unsupported scheme {scheme!r}; expected 'io' or 'bio'")

    labels: list[int] = []
    span_idx = 0
    num_spans = len(spans)
    active_span_idx: int | None = None

    for tok_start, tok_end in offset_mapping:
        if tok_start == 0 and tok_end == 0:
            labels.append(-100)
            active_span_idx = None
            continue

        while tok_start < tok_end and text[tok_start].isspace():
            tok_start += 1
        while tok_end > tok_start and text[tok_end - 1].isspace():
            tok_end -= 1

        if tok_start == tok_end:
            labels.append(0)
            active_span_idx = None
            continue

        while span_idx < num_spans and spans[span_idx]["end"] <= tok_start:
            span_idx += 1

        if span_idx < num_spans and spans[span_idx]["start"] < tok_end:
            ent_type = spans[span_idx]["label"]
            if norm_scheme == "io":
                prefix_tag = "I"
            else:
                prefix_tag = "I" if span_idx == active_span_idx else "B"
            labels.append(label2id[f"{prefix_tag}-{ent_type}"])
            active_span_idx = span_idx
        else:
            labels.append(0)
            active_span_idx = None

    return labels


def align_spans_to_bio_labels(
    text: str,
    offset_mapping: list[tuple[int, int]],
    spans: list[dict[str, Any]],
    label2id: dict[str, int] = PII_LABEL2ID,
) -> list[int]:
    """Legacy wrapper aligning spans to BIO tags."""
    return align_spans_to_labels(
        text=text,
        offset_mapping=offset_mapping,
        spans=spans,
        label2id=label2id,
        scheme="bio",
    )


class PIIDataset(Dataset):
    """Pre-tokenized IO/BIO dataset for Head 3 (PII & Secrets NER)."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        tokenizer,
        max_length: int = 512,
        wrap_user_role: bool = True,
        role_prefix: str = "[USER] ",
        entity_types: tuple[str, ...] = PII_ENTITY_TYPES,
        label2id: dict[str, int] = PII_IO_LABEL2ID,
        scheme: str = "io",
        batch_encode_size: int = 2048,
    ):
        prefix = role_prefix if wrap_user_role else ""
        shift = len(prefix)
        allowed_labels = set(entity_types)

        raw_texts = dataframe["text"].astype(str).tolist()
        texts = [f"{prefix}{t}" for t in raw_texts] if prefix else raw_texts
        raw_spans_col = (
            dataframe["spans"].tolist()
            if "spans" in dataframe.columns
            else [[] for _ in raw_texts]
        )
        self.sources = (
            dataframe["source"].astype(str).tolist()
            if "source" in dataframe.columns
            else ["unknown"] * len(texts)
        )

        self.input_ids: list[list[int]] = []
        self.attention_masks: list[list[int]] = []
        self.labels: list[list[int]] = []
        self.is_clean_negatives: list[bool] = []

        for start_i in range(0, len(texts), batch_encode_size):
            end_i = min(len(texts), start_i + batch_encode_size)
            chunk_texts = texts[start_i:end_i]
            chunk_raw_spans = raw_spans_col[start_i:end_i]

            encoded = tokenizer(
                chunk_texts,
                padding=False,
                truncation=True,
                max_length=max_length,
                return_offsets_mapping=True,
            )

            for row_text, raw_sp, ids, attn, offsets in zip(
                chunk_texts,
                chunk_raw_spans,
                encoded["input_ids"],
                encoded["attention_mask"],
                encoded["offset_mapping"],
            ):
                parsed = _parse_pii_spans(raw_sp)
                clean_spans = resolve_overlapping_spans(
                    parsed,
                    text=row_text,
                    shift=shift,
                    allowed_labels=allowed_labels,
                )
                tag_ids = align_spans_to_labels(
                    text=row_text,
                    offset_mapping=offsets,
                    spans=clean_spans,
                    label2id=label2id,
                    scheme=scheme,
                )
                self.input_ids.append(ids)
                self.attention_masks.append(attn)
                self.labels.append(tag_ids)
                self.is_clean_negatives.append(len(clean_spans) == 0)

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_masks[idx],
            "labels": self.labels[idx],
            "source": self.sources[idx],
            "is_clean_negative": self.is_clean_negatives[idx],
        }


class PIICollator:
    """Dynamically pads each batch to its longest sequence (labels padded with -100)."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = int(pad_token_id)

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        batch_size = len(batch)
        max_len = max(len(item["input_ids"]) for item in batch)

        input_ids = torch.full(
            (batch_size, max_len), self.pad_token_id, dtype=torch.long
        )
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
        labels = torch.full((batch_size, max_len), -100, dtype=torch.long)

        for i, item in enumerate(batch):
            seq_len = len(item["input_ids"])
            input_ids[i, :seq_len] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[i, :seq_len] = torch.tensor(
                item["attention_mask"], dtype=torch.long
            )
            labels[i, :seq_len] = torch.tensor(item["labels"], dtype=torch.long)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "sources": [str(item["source"]) for item in batch],
            "is_clean_negatives": [bool(item["is_clean_negative"]) for item in batch],
        }


def compute_pii_class_weights(
    dataset: PIIDataset,
    num_classes: int = len(PII_IO_LABELS),
    bio_labels: tuple[str, ...] | list[str] = PII_IO_LABELS,
    o_weight: float = 0.5,
    min_entity_weight: float = 1.0,
    max_entity_weight: float = 3.0,
) -> tuple[torch.Tensor, list[int]]:
    """
    Compute dampened sqrt class weights per canonical entity label from aligned
    training token counts (summing B-<TYPE> and I-<TYPE> tokens together):
      O (0) -> o_weight (0.5)
      each entity label t -> clamp(sqrt(median_label_token_count / count_t), min_entity_weight, max_entity_weight)
    Both B-<TYPE> and I-<TYPE> receive the same label weight so boundary/continuation loss stays balanced.
    """
    counts = np.zeros(num_classes, dtype=np.int64)
    for seq_labels in dataset.labels:
        for lbl_id in seq_labels:
            if 0 <= lbl_id < num_classes:
                counts[lbl_id] += 1

    label_token_counts: dict[str, int] = {}
    for c in range(1, num_classes):
        tag = bio_labels[c]
        ent = tag.split("-", 1)[1] if "-" in tag else tag
        label_token_counts[ent] = label_token_counts.get(ent, 0) + int(counts[c])

    positive_label_counts = [cnt for cnt in label_token_counts.values() if cnt > 0]
    median_cnt = (
        float(np.median(positive_label_counts)) if positive_label_counts else 1.0
    )

    label_weights: dict[str, float] = {}
    for ent, cnt in label_token_counts.items():
        if cnt <= 0:
            raw_w = float(max_entity_weight)
        else:
            raw_w = math.sqrt(median_cnt / float(cnt))
        label_weights[ent] = float(
            min(max_entity_weight, max(min_entity_weight, raw_w))
        )

    weights = np.ones(num_classes, dtype=np.float32)
    weights[0] = float(o_weight)
    for c in range(1, num_classes):
        tag = bio_labels[c]
        ent = tag.split("-", 1)[1] if "-" in tag else tag
        weights[c] = label_weights[ent]

    return torch.tensor(weights, dtype=torch.float32), counts.tolist()


def load_pii_splits(
    train_path: str | Path,
    test_path: str | Path,
    val_split: float = 0.1,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load Head 3 train.parquet and test.parquet, carving a source + rarest-label
    stratified validation split from train.parquet so test.parquet stays held out.
    """
    train_full_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)

    if val_split <= 0.0:
        return (
            train_full_df.reset_index(drop=True),
            test_df.iloc[0:0].copy(),
            test_df.reset_index(drop=True),
        )

    sources = (
        train_full_df["source"].astype(str).tolist()
        if "source" in train_full_df.columns
        else ["unknown"] * len(train_full_df)
    )
    row_labels: list[set[str]] = []
    presence_counts: Counter[str] = Counter()
    for raw_sp in train_full_df["spans"]:
        present = {sp["label"] for sp in _parse_pii_spans(raw_sp)}
        row_labels.append(present)
        for lbl in present:
            presence_counts[lbl] += 1

    strat_keys: list[str] = []
    primaries: list[str] = []
    for src, present in zip(sources, row_labels):
        primary = (
            "CLEAN_O"
            if not present
            else min(present, key=lambda l: (presence_counts[l], l))
        )
        primaries.append(primary)
        strat_keys.append(f"{src}::{primary}")

    # Multi-stage singleton fallback so train_test_split never fails on classes with < 2 rows.
    key_counts = Counter(strat_keys)
    safe_keys = [
        k if key_counts[k] >= 2 else pri for k, pri in zip(strat_keys, primaries)
    ]
    safe_counts = Counter(safe_keys)
    safe_keys = [k if safe_counts[k] >= 2 else "__RARE__" for k in safe_keys]
    final_counts = Counter(safe_keys)
    if final_counts.get("__RARE__", 0) == 1:
        top_key = final_counts.most_common(1)[0][0]
        safe_keys = [top_key if k == "__RARE__" else k for k in safe_keys]

    train_df, val_df = train_test_split(
        train_full_df,
        test_size=val_split,
        stratify=safe_keys,
        random_state=seed,
        shuffle=True,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )
