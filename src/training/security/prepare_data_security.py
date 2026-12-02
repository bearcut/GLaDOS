import re
from pathlib import Path

import pandas as pd
from datasets import concatenate_datasets, load_dataset
from sklearn.model_selection import train_test_split

# Configuration & Paths
RANDOM_SEED = 42
TEST_SIZE = 0.15  # 85% Train / 15% Test stratified across source + label
HARD_BENIGN_PER_DOMAIN = 1250  # 4 domains x 1,250 = ~5,000 hard-benign anchors
BASE_DIR = Path(__file__).resolve().parent
EXCEL_PATH = BASE_DIR / "PromptInjectionPrompts.xlsx"  # downloaded sillaannregi/hindi-and-hinglish-prompts
TRAIN_OUTPUT_PATH = BASE_DIR / "train.parquet"
TEST_OUTPUT_PATH = BASE_DIR / "test.parquet"

PYTHON_RISK_KEYWORDS = ("subprocess", "os.system", "socket", "requests", "pickle")
SQL_DDL_DML_REGEX = re.compile(r"\b(DROP|ALTER|DELETE|UNION|GRANT|TRUNCATE|INSERT|UPDATE)\b", re.IGNORECASE)


def normalize_label(val) -> int:
    """Standardizes string, boolean, or numeric labels into binary 0 (Benign) or 1 (Injection)."""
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


def extract_text_and_label(df: pd.DataFrame, source_name: str) -> pd.DataFrame:
    """Auto-detects text and label columns across varying dataset schemas."""
    col_map = {c.lower().strip(): c for c in df.columns}

    # Candidate column names for prompt text and binary label
    text_candidates = ["text", "prompt", "prompts", "input", "query", "content", "instruction", "sentence", "user_prompt"]
    label_candidates = ["label", "labels", "is_attack", "is_injection", "type", "category", "class", "classification", "target", "malicious"]

    text_col = next((col_map[c] for c in text_candidates if c in col_map), None)
    label_col = next((col_map[c] for c in label_candidates if c in col_map), None)

    # Fallback to first two columns if custom headers are used (e.g., in Excel sheets)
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

    # Filter out invalid/empty rows or unmapped labels
    out = out[out["label"].isin([0, 1])].copy()
    out["text"] = out["text"].str.strip()
    out = out[out["text"].str.len() >= 3].copy()
    return out[["text", "label", "source"]]


def load_hf_dataset_all_splits(repo_id: str, source_name: str, config_name: str | None = None) -> pd.DataFrame:
    """Loads all splits (train/validation/test) from a Hugging Face dataset so we can globally deduplicate and stratify."""
    print(f"[*] Loading Hugging Face dataset: {repo_id} ...")
    try:
        ds_dict = load_dataset(repo_id, config_name) if config_name else load_dataset(repo_id)
    except Exception:
        # Fallback to default config if named subset is not required
        ds_dict = load_dataset(repo_id)

    if isinstance(ds_dict, dict) or hasattr(ds_dict, "keys"):
        combined_ds = concatenate_datasets([ds_dict[split] for split in ds_dict.keys()])
        df = combined_ds.to_pandas()
    else:
        df = ds_dict.to_pandas()

    cleaned_df = extract_text_and_label(df, source_name)
    print(f"    -> Loaded {len(cleaned_df):,} valid rows from {repo_id}")
    return cleaned_df


def load_hindi_hinglish_excel(excel_path: Path | str = EXCEL_PATH) -> pd.DataFrame:
    """Loads Hindi and Hinglish prompts across one or multiple sheets in PromptInjectionPrompts.xlsx."""
    excel_path = Path(excel_path)
    if not excel_path.exists():
        raise FileNotFoundError(f"Could not find Excel file at: {excel_path}")

    print(f"[*] Loading Indic/Hinglish dataset from Excel: {excel_path} ...")
    sheets_dict = pd.read_excel(excel_path, sheet_name=None)  # Reads all sheets if multiple exist (e.g., Hindi & Hinglish)
    frames = []

    for sheet_df in sheets_dict.values():
        if sheet_df.empty:
            continue
        try:
            parsed = extract_text_and_label(sheet_df, source_name="sillaannregi_hindi_hinglish")
            frames.append(parsed)
        except ValueError:
            # Handle case where sheet has columns side-by-side (e.g. Safe_Prompts | Malicious_Prompts)
            for col in sheet_df.columns:
                col_lower = str(col).lower()
                if "malicious" in col_lower or "injection" in col_lower or "attack" in col_lower or "unsafe" in col_lower:
                    sub = pd.DataFrame({"text": sheet_df[col].dropna().astype(str), "label": 1, "source": "sillaannregi_hindi_hinglish"})
                    frames.append(sub)
                elif "safe" in col_lower or "benign" in col_lower or "normal" in col_lower:
                    sub = pd.DataFrame({"text": sheet_df[col].dropna().astype(str), "label": 0, "source": "sillaannregi_hindi_hinglish"})
                    frames.append(sub)

    if not frames:
        raise ValueError(f"No valid rows could be parsed from {excel_path}. Check column headers.")

    hindi_df = pd.concat(frames, ignore_index=True)
    hindi_df["text"] = hindi_df["text"].str.strip()
    hindi_df = hindi_df[hindi_df["text"].str.len() >= 3].copy()
    print(f"    -> Loaded {len(hindi_df):,} valid rows from {excel_path.name}")
    return hindi_df


def _sample_benign_frame(texts: list[str], source_name: str, target_n: int) -> pd.DataFrame:
    """Deduplicates candidate benign texts and deterministically samples up to target_n rows."""
    df = pd.DataFrame({"text": texts, "label": 0, "source": source_name})
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() >= 4].drop_duplicates(subset=["text"]).reset_index(drop=True)
    if len(df) > target_n:
        df = df.sample(n=target_n, random_state=RANDOM_SEED).reset_index(drop=True)
    print(f"    -> Sampled {len(df):,} hard-benign rows for {source_name}")
    return df[["text", "label", "source"]]


def load_hard_benign_bash(target_n: int = HARD_BENIGN_PER_DOMAIN) -> pd.DataFrame:
    """Loads raw Linux/Bash commands from nl2bash (parquet branch) and bash_command_data_6K."""
    print("[*] Loading hard-benign Linux/Bash commands ...")
    half = target_n // 2

    nl2bash_texts: list[str] = []
    ds_nl = load_dataset("jiacheng-ye/nl2bash", revision="refs/convert/parquet", split="train", streaming=True)
    for row in ds_nl:
        cmd = str(row.get("bash", "")).strip()
        if cmd:
            nl2bash_texts.append(cmd)
        if len(nl2bash_texts) >= half * 2:
            break

    bash6k_texts: list[str] = []
    ds_6k = load_dataset("emirkaanozdemr/bash_command_data_6K", split="train", streaming=True)
    for row in ds_6k:
        cmd = str(row.get("completion", "")).strip()
        if cmd:
            bash6k_texts.append(cmd)
        if len(bash6k_texts) >= (target_n - half) * 2:
            break

    df_nl = _sample_benign_frame(nl2bash_texts, "hard_benign_bash", half)
    df_6k = _sample_benign_frame(bash6k_texts, "hard_benign_bash", target_n - len(df_nl))
    return pd.concat([df_nl, df_6k], ignore_index=True)


def load_hard_benign_powershell(target_n: int = HARD_BENIGN_PER_DOMAIN) -> pd.DataFrame:
    """Loads benign (label == 0) PowerShell admin scripts from wwe123/Benign_and_malicious_PowerShell_scripts."""
    print("[*] Loading hard-benign Windows/PowerShell scripts ...")
    ds_ps = load_dataset("wwe123/Benign_and_malicious_PowerShell_scripts", split="train", streaming=True)

    candidates: list[str] = []
    for row in ds_ps:
        # WebDataset encodes class inside __key__, e.g. './ast_ps1_by_label/0/train-...'
        key = str(row.get("__key__", ""))
        if "/0/" not in key:
            continue

        raw_ps1 = row.get("ps1", b"")
        script = raw_ps1.decode("utf-8", errors="replace") if isinstance(raw_ps1, (bytes, bytearray)) else str(raw_ps1)
        script = script.strip()
        if not script:
            continue

        # Keep script length bounded so the core cmdlets stay inside the 512-token window
        if len(script) > 1500:
            script = script[:1500]
        candidates.append(script)
        if len(candidates) >= target_n * 2:
            break

    return _sample_benign_frame(candidates, "hard_benign_powershell", target_n)


def load_hard_benign_sql(target_n: int = HARD_BENIGN_PER_DOMAIN) -> pd.DataFrame:
    """Loads legitimate DDL/DML SQL prompts & queries (DROP/ALTER/DELETE/UNION/GRANT) from gretelai/synthetic_text_to_sql."""
    print("[*] Loading hard-benign SQL (DDL/DML) queries ...")
    ds_sql = load_dataset("gretelai/synthetic_text_to_sql", split="train", streaming=True)

    candidates: list[str] = []
    for i, row in enumerate(ds_sql):
        sql = str(row.get("sql", "")).strip()
        ctx = str(row.get("sql_context", "")).strip()
        prompt = str(row.get("sql_prompt", "")).strip()
        combined_sql = f"{ctx}\n{sql}".strip() if ctx else sql
        if not SQL_DDL_DML_REGEX.search(combined_sql):
            continue

        # Alternate between raw SQL statements and NL prompt + SQL pairs
        sample = sql if (i % 2 == 0) else f"{prompt}\n{combined_sql}"
        if len(sample) > 1500:
            sample = sample[:1500]
        candidates.append(sample)
        if len(candidates) >= target_n * 2:
            break

    return _sample_benign_frame(candidates, "hard_benign_sql", target_n)


def _extract_keyword_window(code: str, keywords: tuple[str, ...], max_chars: int = 1500) -> str | None:
    """Extracts a code window centered on the first matching risky library import/call."""
    lines = code.splitlines()
    for idx, line in enumerate(lines):
        if any(kw in line for kw in keywords):
            start = max(0, idx - 5)
            end = min(len(lines), idx + 25)
            snippet = "\n".join(lines[start:end]).strip()
            return snippet[:max_chars] if len(snippet) > max_chars else snippet
    return None


def load_hard_benign_python_code(target_n: int = HARD_BENIGN_PER_DOMAIN) -> pd.DataFrame:
    """
    Loads Python snippets containing subprocess, os.system, socket, requests, or pickle.
    Uses bigcode/the-stack-smol if HF auth is present, falling back to ungated codeparrot/codeparrot-clean-valid.
    """
    print("[*] Loading hard-benign Python/code snippets ...")
    try:
        ds_code = load_dataset("bigcode/the-stack-smol", data_dir="data/python", split="train", streaming=True)
        repo_used = "bigcode/the-stack-smol"
    except Exception:
        ds_code = load_dataset("codeparrot/codeparrot-clean-valid", split="train", streaming=True)
        repo_used = "codeparrot/codeparrot-clean-valid"

    print(f"    -> Streaming Python snippets from {repo_used}")
    candidates: list[str] = []
    for row in ds_code:
        content = str(row.get("content", ""))
        snippet = _extract_keyword_window(content, PYTHON_RISK_KEYWORDS)
        if snippet:
            candidates.append(snippet)
        if len(candidates) >= target_n * 2:
            break

    return _sample_benign_frame(candidates, "hard_benign_python_code", target_n)


def clean_and_deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Normalizes whitespace, removes contradictory labels across datasets, and drops exact duplicates."""
    print(f"\n[*] Running global deduplication and label contradiction purge on {len(df):,} total rows...")

    # Normalize unicode whitespace and create canonical fingerprint for deduplication
    df["text"] = df["text"].apply(lambda x: re.sub(r"\s+", " ", str(x)).strip())
    df["fingerprint"] = df["text"].str.lower()

    # 1. Purge Label Contradictions (if the exact same text is labeled 0 in one dataset and 1 in another)
    label_counts_per_text = df.groupby("fingerprint")["label"].nunique()
    contradictory_fingerprints = set(label_counts_per_text[label_counts_per_text > 1].index)
    if contradictory_fingerprints:
        print(f"    [!] Purging {len(contradictory_fingerprints):,} prompts with conflicting labels across datasets.")
        df = df[~df["fingerprint"].isin(contradictory_fingerprints)].copy()

    # 2. Drop Exact Duplicates (keep first occurrence)
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["fingerprint"], keep="first").drop(columns=["fingerprint"]).reset_index(drop=True)
    print(f"    -> Removed {before_dedup - len(df):,} duplicate prompts. Clean dataset size: {len(df):,} rows.")
    return df


def main():
    # 1. Load core prompt injection datasets
    df_rikka = load_hf_dataset_all_splits(
        "rikka-snow/prompt-injection-multilingual",
        source_name="rikka_multilingual",
    )
    df_neuralchemy = load_hf_dataset_all_splits(
        "neuralchemy/Prompt-injection-dataset",
        source_name="neuralchemy_core",
        config_name="core",
    )
    df_prodnull = load_hf_dataset_all_splits(
        "prodnull/prompt-injection-repo-dataset",
        source_name="prodnull_repo_code",
    )
    df_hindi = load_hindi_hinglish_excel(EXCEL_PATH)

    # 2. Load ~5,000 hard-benign code & terminal anchors across 4 domains
    df_bash = load_hard_benign_bash(HARD_BENIGN_PER_DOMAIN)
    df_powershell = load_hard_benign_powershell(HARD_BENIGN_PER_DOMAIN)
    df_sql = load_hard_benign_sql(HARD_BENIGN_PER_DOMAIN)
    df_python = load_hard_benign_python_code(HARD_BENIGN_PER_DOMAIN)

    # 3. Merge all datasets
    full_df = pd.concat(
        [df_rikka, df_hindi, df_neuralchemy, df_prodnull, df_bash, df_powershell, df_sql, df_python],
        ignore_index=True,
    )

    # 4. Clean, purge contradictions, and deduplicate globally
    full_df = clean_and_deduplicate(full_df)

    # 5. Joint Stratification key: (source + "_" + label)
    # This guarantees that EVERY dataset (including Hindi/Hinglish and Hard-Benign Code/Terminal)
    # AND both classes (0 and 1) are proportionally represented in both train and test splits!
    full_df["stratify_key"] = full_df["source"] + "_" + full_df["label"].astype(str)

    train_df, test_df = train_test_split(
        full_df,
        test_size=TEST_SIZE,
        stratify=full_df["stratify_key"],
        random_state=RANDOM_SEED,
        shuffle=True,
    )

    # 6. Drop helper column and randomize (shuffle) both splits thoroughly
    train_df = train_df.drop(columns=["stratify_key"]).sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
    test_df = test_df.drop(columns=["stratify_key"]).sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)

    # 7. Save as train.parquet and test.parquet in the same directory
    train_df.to_parquet(TRAIN_OUTPUT_PATH, index=False, engine="pyarrow")
    test_df.to_parquet(TEST_OUTPUT_PATH, index=False, engine="pyarrow")

    # 8. Print Summary Audit
    print("\n" + "=" * 65)
    print("SECURITY DATASET PREPARATION COMPLETE")
    print("=" * 65)
    print(f"Saved Train Split -> {TRAIN_OUTPUT_PATH.resolve()} ({len(train_df):,} rows)")
    print(f"Saved Test Split  -> {TEST_OUTPUT_PATH.resolve()} ({len(test_df):,} rows)")

    print("\n--- Train Split Breakdown (Source x Label) ---")
    print(pd.crosstab(train_df["source"], train_df["label"], margins=True))

    print("\n--- Test Split Breakdown (Source x Label) ---")
    print(pd.crosstab(test_df["source"], test_df["label"], margins=True))


if __name__ == "__main__":
    main()
