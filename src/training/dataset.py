"""PyTorch Dataset, dynamic collator, and split helpers for Head 1 (Security) & multi-task training."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from torch.utils.data import Dataset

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
            self.buckets = ["benign" if y == 0 else "prompt_injection" for y in self.labels_sec]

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

    def __call__(self, batch: list[dict[str, str | int]]) -> dict[str, torch.Tensor | list[str]]:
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
            "label_sec": torch.tensor([item["label_sec"] for item in batch], dtype=torch.long),
            "label_route": torch.tensor([item["label_route"] for item in batch], dtype=torch.long),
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
        return train_full_df.reset_index(drop=True), test_df.iloc[0:0].copy(), test_df.reset_index(drop=True)

    if "source" in train_full_df.columns:
        stratify_key = train_full_df["source"].astype(str) + "_" + train_full_df["label"].astype(str)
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
            return [normalizer.format_conversation([{"role": "user", "content": t}]) for t in raw_texts]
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
        self.texts = _normalize_texts(raw_texts, normalizer=normalizer, wrap_user_role=wrap_user_role)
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

    def __call__(self, batch: list[dict[str, str | np.ndarray]]) -> dict[str, torch.Tensor | list[str]]:
        texts = [str(item["text"]) for item in batch]
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        targets = torch.from_numpy(np.stack([item["target_route"] for item in batch]).astype(np.float32))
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
        return train_full_df.reset_index(drop=True), test_df.iloc[0:0].copy(), test_df.reset_index(drop=True)

    mean_score = train_full_df[list(dimensions)].to_numpy(dtype=np.float32).mean(axis=1)
    diff_bins = pd.qcut(mean_score, q=5, labels=False, duplicates="drop").astype(int)

    if "group_id" in train_full_df.columns:
        n_splits = max(2, round(1.0 / val_split))
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        tr_idx, val_idx = next(sgkf.split(train_full_df, diff_bins, train_full_df["group_id"].astype(str)))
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
