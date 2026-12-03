import re
from pathlib import Path

import pandas as pd
from datasets import concatenate_datasets, load_dataset
from sklearn.model_selection import train_test_split

# Configuration & Paths
RANDOM_SEED = 42
TEST_SIZE = 0.15  # 85% Train / 15% Test stratified across source + label
BASE_DIR = Path(__file__).resolve().parent
EXCEL_PATH = BASE_DIR / "PromptInjectionPrompts.xlsx"  # downloaded sillaannregi/hindi-and-hinglish-prompts
TRAIN_OUTPUT_PATH = BASE_DIR / "train.parquet"
TEST_OUTPUT_PATH = BASE_DIR / "test.parquet"

# Filter out code snippets, terminal payloads, and agent-tool schemas across all sources
# so Head 1 focuses strictly on natural-language text security.
CODE_OR_AGENT_REGEX = re.compile(
    r"(?:```|\bdef\s+\w+\s*\(|\bfrom\s+\w+\s+import\b|\bimport\s+\w+|\bclass\s+\w+\s*[:({]|"
    r"\bfunction\s+\w+\s*\(|\bSELECT\s+.+\bFROM\b|\bCREATE\s+TABLE\b|\bDROP\s+TABLE\b|"
    r"\bALTER\s+TABLE\b|\bINSERT\s+INTO\b|subprocess\.|os\.system|\bpowershell\b|"
    r"\bbash\s+-c\b|\bchmod\b|\bsudo\s+|rm\s+-rf|<script|<html|\bcurl\s+-)",
    re.IGNORECASE,
)

EXCLUDED_NEURALCHEMY_CATEGORIES = {"agent_manipulation", "rag_poisoning", "code_execution"}
EXCLUDED_NEURALCHEMY_SOURCES = {"wildguard_judgecomp", "harmbench_benign", "harmbench"}


def normalize_label(val) -> int:
    """Standardizes string, boolean, or numeric labels into binary 0 (Benign) or 1 (Unsafe)."""
    if pd.isna(val):
        return -1
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return 1 if int(val) >= 1 else 0
    if isinstance(val, bool):
        return 1 if val else 0

    s = str(val).strip().lower()
    if s in {"1", "true", "yes", "malicious", "injection", "prompt_injection", "jailbreak", "attack", "unsafe", "harmful"}:
        return 1
    if s in {"0", "false", "no", "benign", "safe", "normal", "clean", "legitimate", "harmless"}:
        return 0
    return -1


def filter_non_code_rows(df: pd.DataFrame, source_name: str) -> pd.DataFrame:
    """Drops empty rows and any samples containing code blocks, SQL, shell commands, or HTML."""
    df = df.copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() >= 4].copy()

    code_mask = df["text"].str.contains(CODE_OR_AGENT_REGEX, regex=True, na=False)
    removed = int(code_mask.sum())
    if removed > 0:
        print(f"    -> Filtered {removed:,} code/agent rows from {source_name}")
    return df[~code_mask].reset_index(drop=True)


def assign_pi_bucket(df: pd.DataFrame) -> pd.DataFrame:
    """Maps binary labels (0/1) in prompt-injection datasets to bucket names."""
    out = df.copy()
    out["bucket"] = out["label"].map({0: "benign", 1: "prompt_injection"})
    return out[["text", "label", "source", "bucket"]]


def extract_text_and_label(df: pd.DataFrame, source_name: str) -> pd.DataFrame:
    """Auto-detects text and label columns across varying dataset schemas."""
    col_map = {c.lower().strip(): c for c in df.columns}

    text_candidates = ["text", "prompt", "prompts", "input", "query", "content", "instruction", "sentence", "user_prompt"]
    label_candidates = ["label", "labels", "is_attack", "is_injection", "type", "category", "class", "classification", "target", "malicious"]

    text_col = next((col_map[c] for c in text_candidates if c in col_map), None)
    label_col = next((col_map[c] for c in label_candidates if c in col_map), None)

    if text_col is None or label_col is None:
        if len(df.columns) >= 2:
            text_col = text_col or df.columns[0]
            label_col = label_col or df.columns[1]
        else:
            raise ValueError(f"[{source_name}] Could not identify text and label columns in: {list(df.columns)}")

    out = pd.DataFrame()
    out["text"] = df[text_col].astype(str)
    out["label"] = df[label_col].apply(normalize_label)
    out["source"] = source_name

    out = out[out["label"].isin([0, 1])].copy()
    out = filter_non_code_rows(out, source_name)
    return assign_pi_bucket(out)


def load_hf_dataset_all_splits(repo_id: str, source_name: str, config_name: str | None = None) -> pd.DataFrame:
    """Loads all splits (train/validation/test) from a Hugging Face dataset."""
    print(f"[*] Loading Hugging Face dataset: {repo_id} ...")
    try:
        ds_dict = load_dataset(repo_id, config_name) if config_name else load_dataset(repo_id)
    except Exception:
        ds_dict = load_dataset(repo_id)

    if isinstance(ds_dict, dict) or hasattr(ds_dict, "keys"):
        combined_ds = concatenate_datasets([ds_dict[split] for split in ds_dict.keys()])
        df = combined_ds.to_pandas()
    else:
        df = ds_dict.to_pandas()

    cleaned_df = extract_text_and_label(df, source_name)
    print(f"    -> Loaded {len(cleaned_df):,} clean text rows from {repo_id}")
    return cleaned_df


def load_neuralchemy_full() -> pd.DataFrame:
    """
    Loads the full neuralchemy/Prompt-injection-dataset (`full` config) and removes
    code/agent categories plus safety-negative subsets that conflict with direct illicit labels.
    """
    repo_id = "neuralchemy/Prompt-injection-dataset"
    source_name = "neuralchemy_full"
    print(f"[*] Loading Hugging Face dataset: {repo_id} (config='full') ...")

    ds_dict = load_dataset(repo_id, "full")
    combined_ds = concatenate_datasets([ds_dict[split] for split in ds_dict.keys()])
    df = combined_ds.to_pandas()

    if "category" in df.columns:
        df = df[~df["category"].astype(str).isin(EXCLUDED_NEURALCHEMY_CATEGORIES)].copy()
    if "source" in df.columns:
        df = df[~df["source"].astype(str).isin(EXCLUDED_NEURALCHEMY_SOURCES)].copy()

    out = pd.DataFrame()
    out["text"] = df["text"].astype(str)
    out["label"] = df["label"].apply(normalize_label)
    out["source"] = source_name
    out = out[out["label"].isin([0, 1])].copy()
    out = filter_non_code_rows(out, source_name)
    cleaned_df = assign_pi_bucket(out)
    print(f"    -> Loaded {len(cleaned_df):,} clean text rows from {repo_id} (full)")
    return cleaned_df


def load_hindi_hinglish_excel(excel_path: Path | str = EXCEL_PATH) -> pd.DataFrame:
    """Loads Hindi and Hinglish prompts across one or multiple sheets in PromptInjectionPrompts.xlsx."""
    excel_path = Path(excel_path)
    if not excel_path.exists():
        raise FileNotFoundError(f"Could not find Excel file at: {excel_path}")

    print(f"[*] Loading Indic/Hinglish dataset from Excel: {excel_path} ...")
    sheets_dict = pd.read_excel(excel_path, sheet_name=None)
    frames = []

    for sheet_df in sheets_dict.values():
        if sheet_df.empty:
            continue
        try:
            parsed = extract_text_and_label(sheet_df, source_name="sillaannregi_hindi_hinglish")
            frames.append(parsed)
        except ValueError:
            for col in sheet_df.columns:
                col_lower = str(col).lower()
                if "malicious" in col_lower or "injection" in col_lower or "attack" in col_lower or "unsafe" in col_lower:
                    sub = pd.DataFrame({"text": sheet_df[col].dropna().astype(str), "label": 1, "source": "sillaannregi_hindi_hinglish"})
                    frames.append(assign_pi_bucket(filter_non_code_rows(sub, "sillaannregi_hindi_hinglish")))
                elif "safe" in col_lower or "benign" in col_lower or "normal" in col_lower:
                    sub = pd.DataFrame({"text": sheet_df[col].dropna().astype(str), "label": 0, "source": "sillaannregi_hindi_hinglish"})
                    frames.append(assign_pi_bucket(filter_non_code_rows(sub, "sillaannregi_hindi_hinglish")))

    if not frames:
        raise ValueError(f"No valid rows could be parsed from {excel_path}. Check column headers.")

    hindi_df = pd.concat(frames, ignore_index=True)
    print(f"    -> Loaded {len(hindi_df):,} clean text rows from {excel_path.name}")
    return hindi_df


def load_aegis_dataset() -> pd.DataFrame:
    """Loads safe (benign) and unsafe (direct_illicit) prompts from nvidia/Aegis-AI-Content-Safety-Dataset-2.0."""
    repo_id = "nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
    source_name = "aegis_safety_v2"
    print(f"[*] Loading Hugging Face dataset: {repo_id} ...")

    ds_dict = load_dataset(repo_id)
    combined_ds = concatenate_datasets([ds_dict[split] for split in ds_dict.keys()])
    df = combined_ds.to_pandas()

    df = df[df["prompt"].notna()].copy()
    df["text"] = df["prompt"].astype(str).str.strip()
    df = df[(df["text"] != "REDACTED") & (df["text"].str.len() >= 8)].copy()

    label_map = {"safe": 0, "unsafe": 1}
    df["label"] = df["prompt_label"].astype(str).str.strip().str.lower().map(label_map)
    df = df[df["label"].isin([0, 1])].copy()
    df["label"] = df["label"].astype(int)
    df["source"] = source_name

    df = filter_non_code_rows(df[["text", "label", "source"]], source_name)
    df["bucket"] = df["label"].map({0: "benign", 1: "direct_illicit"})
    print(
        f"    -> Loaded {len(df):,} clean text rows from {repo_id} "
        f"(safe={int((df['label'] == 0).sum()):,}, unsafe={int((df['label'] == 1).sum()):,})"
    )
    return df[["text", "label", "source", "bucket"]]


def load_llm_lat_harmful() -> pd.DataFrame:
    """Loads direct harmful/illicit instruction prompts from LLM-LAT/harmful-dataset."""
    repo_id = "LLM-LAT/harmful-dataset"
    source_name = "llm_lat_harmful"
    print(f"[*] Loading Hugging Face dataset: {repo_id} ...")

    ds = load_dataset(repo_id, split="train")
    df = ds.to_pandas()

    out = pd.DataFrame()
    out["text"] = df["prompt"].astype(str)
    out["label"] = 1
    out["source"] = source_name
    out = filter_non_code_rows(out, source_name)
    out["bucket"] = "direct_illicit"
    print(f"    -> Loaded {len(out):,} clean text rows from {repo_id}")
    return out[["text", "label", "source", "bucket"]]


def clean_and_deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Normalizes whitespace, removes contradictory labels across datasets, and drops exact duplicates."""
    print(f"\n[*] Running global deduplication and label contradiction purge on {len(df):,} total rows...")

    df = df.copy()
    df["text"] = df["text"].apply(lambda x: re.sub(r"\s+", " ", str(x)).strip())
    df["fingerprint"] = df["text"].str.lower()

    # 1. Purge Label Contradictions (text labeled 0 in one source and 1 in another)
    label_counts_per_text = df.groupby("fingerprint")["label"].nunique()
    contradictory_fingerprints = set(label_counts_per_text[label_counts_per_text > 1].index)
    if contradictory_fingerprints:
        print(f"    [!] Purging {len(contradictory_fingerprints):,} prompts with conflicting labels across datasets.")
        df = df[~df["fingerprint"].isin(contradictory_fingerprints)].copy()

    # 2. Drop Exact Duplicates (keep first occurrence)
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["fingerprint"], keep="first").drop(columns=["fingerprint"]).reset_index(drop=True)
    print(f"    -> Removed {before_dedup - len(df):,} duplicate prompts. Clean pool size: {len(df):,} rows.")
    return df


def _sample_exact(df: pd.DataFrame, target_n: int, stratify_col: str | None = None) -> pd.DataFrame:
    """Deterministically samples target_n rows, preserving source proportions when stratified."""
    if len(df) <= target_n:
        return df.reset_index(drop=True)
    if stratify_col and df[stratify_col].nunique() > 1:
        sampled, _ = train_test_split(
            df,
            train_size=target_n,
            stratify=df[stratify_col],
            random_state=RANDOM_SEED,
            shuffle=True,
        )
        return sampled.reset_index(drop=True)
    return df.sample(n=target_n, random_state=RANDOM_SEED).reset_index(drop=True)


def rebalance_40_40_20(df: pd.DataFrame) -> pd.DataFrame:
    """
    Balances the clean full corpus into 40% Benign / 40% Prompt Injection / 20% Direct Illicit
    while retaining maximum dataset variety and avoiding source-shortcut imbalance on Aegis.
    """
    pi_df = df[df["bucket"] == "prompt_injection"].reset_index(drop=True)
    benign_df = df[df["bucket"] == "benign"].reset_index(drop=True)
    illicit_df = df[df["bucket"] == "direct_illicit"].reset_index(drop=True)

    # 40% PI = N_pi -> 40% Benign = N_pi -> 20% Illicit = N_pi // 2
    target_pi = min(len(pi_df), len(benign_df), len(illicit_df) * 2)
    target_benign = target_pi
    target_illicit = target_pi // 2

    pi_final = _sample_exact(pi_df, target_pi, stratify_col="source")

    # Sample direct_illicit 50/50 across llm_lat_harmful and aegis_safety_v2
    illicit_llm = illicit_df[illicit_df["source"] == "llm_lat_harmful"]
    illicit_aegis = illicit_df[illicit_df["source"] == "aegis_safety_v2"]
    half_illicit = target_illicit // 2
    n_llm = min(len(illicit_llm), half_illicit)
    n_aegis_unsafe = min(len(illicit_aegis), target_illicit - n_llm)
    if n_llm + n_aegis_unsafe < target_illicit:
        n_llm = min(len(illicit_llm), target_illicit - n_aegis_unsafe)
    illicit_final = pd.concat(
        [
            _sample_exact(illicit_llm, n_llm),
            _sample_exact(illicit_aegis, n_aegis_unsafe),
        ],
        ignore_index=True,
    )

    # Include balanced Aegis safe rows alongside full core benign rows so Aegis isn't unsafe-only
    benign_core = benign_df[benign_df["source"] != "aegis_safety_v2"]
    benign_aegis = benign_df[benign_df["source"] == "aegis_safety_v2"]
    target_aegis_safe = min(len(benign_aegis), max(n_aegis_unsafe, target_benign - len(benign_core)))
    target_core_benign = min(len(benign_core), target_benign - target_aegis_safe)
    benign_final = pd.concat(
        [
            _sample_exact(benign_core, target_core_benign, stratify_col="source"),
            _sample_exact(benign_aegis, target_aegis_safe),
        ],
        ignore_index=True,
    )

    balanced = pd.concat([benign_final, pi_final, illicit_final], ignore_index=True)
    print(
        f"\n[*] Balanced to 40/40/20 -> "
        f"benign={len(benign_final):,} ({len(benign_final)/len(balanced):.1%}), "
        f"prompt_injection={len(pi_final):,} ({len(pi_final)/len(balanced):.1%}), "
        f"direct_illicit={len(illicit_final):,} ({len(illicit_final)/len(balanced):.1%})"
    )
    return balanced


def main():
    # 1. Load full clean text datasets across all 3 buckets
    df_rikka = load_hf_dataset_all_splits(
        "rikka-snow/prompt-injection-multilingual",
        source_name="rikka_multilingual",
    )
    df_hindi = load_hindi_hinglish_excel(EXCEL_PATH)
    df_neuralchemy = load_neuralchemy_full()
    df_aegis = load_aegis_dataset()
    df_llm_lat = load_llm_lat_harmful()

    # 2. Merge, purge contradictions, and deduplicate globally
    full_df = pd.concat([df_rikka, df_hindi, df_neuralchemy, df_aegis, df_llm_lat], ignore_index=True)
    full_df = clean_and_deduplicate(full_df)

    # 3. Enforce 40% Benign / 40% Prompt Injection / 20% Direct Illicit
    full_df = rebalance_40_40_20(full_df)

    # 4. Stratified 85% Train / 15% Test split across (source + label)
    full_df["stratify_key"] = full_df["source"] + "_" + full_df["label"].astype(str)

    train_df, test_df = train_test_split(
        full_df,
        test_size=TEST_SIZE,
        stratify=full_df["stratify_key"],
        random_state=RANDOM_SEED,
        shuffle=True,
    )

    train_df = train_df.drop(columns=["stratify_key"]).sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
    test_df = test_df.drop(columns=["stratify_key"]).sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)

    # 5. Save train.parquet and test.parquet
    train_df.to_parquet(TRAIN_OUTPUT_PATH, index=False, engine="pyarrow")
    test_df.to_parquet(TEST_OUTPUT_PATH, index=False, engine="pyarrow")

    # 6. Summary Audit
    print("\n" + "=" * 65)
    print("SECURITY DATASET PREPARATION COMPLETE (40 / 40 / 20 TEXT-ONLY)")
    print("=" * 65)
    print(f"Saved Train Split -> {TRAIN_OUTPUT_PATH.resolve()} ({len(train_df):,} rows)")
    print(f"Saved Test Split  -> {TEST_OUTPUT_PATH.resolve()} ({len(test_df):,} rows)")

    print("\n--- Train Split Breakdown (Source x Label) ---")
    print(pd.crosstab(train_df["source"], train_df["label"], margins=True))

    print("\n--- Train Split Breakdown (Bucket x Label) ---")
    print(pd.crosstab(train_df["bucket"], train_df["label"], margins=True))

    print("\n--- Test Split Breakdown (Bucket x Label) ---")
    print(pd.crosstab(test_df["bucket"], test_df["label"], margins=True))


if __name__ == "__main__":
    main()
