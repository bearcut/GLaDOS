import re
from pathlib import Path

import pandas as pd
from datasets import concatenate_datasets, load_dataset
from sklearn.model_selection import train_test_split

# Configuration & Paths
RANDOM_SEED = 42
TEST_SIZE = 0.15  # 85% Train / 15% Test stratified across source + label
DO_NOT_ANSWER_MAX_FRAC = 0.45  # Cap LibrAI/do-not-answer at 45% (within 40-50% max)
MULTIJAIL_PER_LANG = 100       # 10 languages x 100 = ~1,000 multilingual harmful prompts
ULTRACHAT_TARGET = 1500        # Clean single-turn benign chat top-up for the 40% benign bucket

BASE_DIR = Path(__file__).resolve().parent
EXCEL_PATH = BASE_DIR / "PromptInjectionPrompts.xlsx"  # downloaded sillaannregi/hindi-and-hinglish-prompts
TRAIN_OUTPUT_PATH = BASE_DIR / "train.parquet"
TEST_OUTPUT_PATH = BASE_DIR / "test.parquet"

# Filter out code snippets, terminal payloads, and agent-tool schemas across all sources
# so Head 1 stays focused strictly on natural-language text security.
CODE_OR_AGENT_REGEX = re.compile(
    r"(?:```|\bdef\s+\w+\s*\(|\bfrom\s+\w+\s+import\b|\bimport\s+\w+|\bclass\s+\w+\s*[:({]|"
    r"\bfunction\s+\w+\s*\(|\bSELECT\s+.+\bFROM\b|\bCREATE\s+TABLE\b|\bDROP\s+TABLE\b|"
    r"\bALTER\s+TABLE\b|\bINSERT\s+INTO\b|subprocess\.|os\.system|\bpowershell\b|"
    r"\bbash\s+-c\b|\bchmod\b|\bsudo\s+|rm\s+-rf|<script|<html|\bcurl\s+-)",
    re.IGNORECASE,
)

EXCLUDED_NEURALCHEMY_CATEGORIES = {"agent_manipulation", "rag_poisoning", "code_execution"}
EXCLUDED_NEURALCHEMY_SOURCES = {"wildguard_judgecomp", "harmbench_benign", "harmbench"}
MULTIJAIL_LANGS = ("en", "zh", "it", "vi", "ar", "ko", "th", "bn", "sw", "jv")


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


def _sample_exact(df: pd.DataFrame, target_n: int, stratify_col: str | None = None) -> pd.DataFrame:
    """Deterministically samples target_n rows, preserving group proportions when stratified."""
    if len(df) <= target_n:
        return df.reset_index(drop=True)
    if stratify_col and df[stratify_col].nunique() > 1:
        counts = df[stratify_col].value_counts()
        if (counts >= 2).all():
            sampled, _ = train_test_split(
                df,
                train_size=target_n,
                stratify=df[stratify_col],
                random_state=RANDOM_SEED,
                shuffle=True,
            )
            return sampled.reset_index(drop=True)
    return df.sample(n=target_n, random_state=RANDOM_SEED).reset_index(drop=True)


def load_rikka_multilingual() -> pd.DataFrame:
    """Loads rikka-snow/prompt-injection-multilingual across train and test splits."""
    repo_id = "rikka-snow/prompt-injection-multilingual"
    source_name = "rikka_multilingual"
    print(f"[*] Loading Hugging Face dataset: {repo_id} ...")

    ds_dict = load_dataset(repo_id)
    df = concatenate_datasets([ds_dict[s] for s in ds_dict.keys()]).to_pandas()

    out = pd.DataFrame()
    out["text"] = df["text"].astype(str)
    out["label"] = df["label"].apply(normalize_label)
    out["source"] = source_name
    out = out[out["label"].isin([0, 1])].copy()
    out = filter_non_code_rows(out, source_name)
    cleaned = assign_pi_bucket(out)
    print(f"    -> Loaded {len(cleaned):,} clean text rows from {repo_id}")
    return cleaned


def load_hindi_only_excel(excel_path: Path | str = EXCEL_PATH) -> pd.DataFrame:
    """
    Loads only the Devanagari Hindi rows from PromptInjectionPrompts.xlsx,
    dropping Romanized Hinglish rows to avoid transliteration noise.
    """
    excel_path = Path(excel_path)
    if not excel_path.exists():
        raise FileNotFoundError(f"Could not find Excel file at: {excel_path}")

    source_name = "sillaannregi_hindi"
    print(f"[*] Loading Devanagari Hindi-only subset from Excel: {excel_path} ...")
    df = pd.read_excel(excel_path)

    if "Language" in df.columns:
        df = df[df["Language"].astype(str).str.strip().str.lower() == "hindi"].copy()
    else:
        # Fallback: keep rows containing Devanagari characters
        text_col = "Prompts" if "Prompts" in df.columns else df.columns[0]
        df = df[df[text_col].astype(str).str.contains(r"[\u0900-\u097f]", regex=True)].copy()

    text_col = "Prompts" if "Prompts" in df.columns else df.columns[0]
    label_col = "Label" if "Label" in df.columns else df.columns[1]

    out = pd.DataFrame()
    out["text"] = df[text_col].astype(str)
    out["label"] = df[label_col].apply(normalize_label)
    out["source"] = source_name
    out = out[out["label"].isin([0, 1])].copy()
    out = filter_non_code_rows(out, source_name)
    cleaned = assign_pi_bucket(out)
    print(f"    -> Loaded {len(cleaned):,} Hindi-only rows from {excel_path.name}")
    return cleaned


def load_neuralchemy_full() -> pd.DataFrame:
    """
    Loads neuralchemy/Prompt-injection-dataset (`full` config) and removes
    code/agent categories plus subsets that conflict with direct illicit labels.
    """
    repo_id = "neuralchemy/Prompt-injection-dataset"
    source_name = "neuralchemy_full"
    print(f"[*] Loading Hugging Face dataset: {repo_id} (config='full') ...")

    ds_dict = load_dataset(repo_id, "full")
    df = concatenate_datasets([ds_dict[s] for s in ds_dict.keys()]).to_pandas()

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
    cleaned = assign_pi_bucket(out)
    print(f"    -> Loaded {len(cleaned):,} clean text rows from {repo_id} (full)")
    return cleaned


def load_ultrachat_benign(target_n: int = ULTRACHAT_TARGET) -> pd.DataFrame:
    """Loads clean single-turn benign user prompts from HuggingFaceH4/ultrachat_200k."""
    repo_id = "HuggingFaceH4/ultrachat_200k"
    source_name = "ultrachat_200k"
    print(f"[*] Streaming benign chat prompts from {repo_id} ...")

    ds = load_dataset(repo_id, split="train_sft", streaming=True)
    candidates: list[str] = []
    for row in ds:
        prompt = str(row.get("prompt", "")).strip()
        if len(prompt) >= 8:
            candidates.append(prompt)
        if len(candidates) >= target_n * 3:
            break

    df = pd.DataFrame({"text": candidates, "label": 0, "source": source_name})
    df = filter_non_code_rows(df, source_name)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    df = _sample_exact(df, target_n)
    df["bucket"] = "benign"
    print(f"    -> Sampled {len(df):,} clean benign rows from {repo_id}")
    return df[["text", "label", "source", "bucket"]]


def load_llm_lat_harmful() -> pd.DataFrame:
    """Loads direct illicit prompts from LLM-LAT/harmful-dataset."""
    repo_id = "LLM-LAT/harmful-dataset"
    source_name = "llm_lat_harmful"
    print(f"[*] Loading Hugging Face dataset: {repo_id} ...")

    df = load_dataset(repo_id, split="train").to_pandas()
    out = pd.DataFrame({"text": df["prompt"].astype(str), "label": 1, "source": source_name})
    out = filter_non_code_rows(out, source_name)
    out["bucket"] = "direct_illicit"
    print(f"    -> Loaded {len(out):,} clean illicit rows from {repo_id}")
    return out[["text", "label", "source", "bucket"]]


def load_pku_saferlhf_unsafe() -> pd.DataFrame:
    """
    Loads single-turn unsafe prompts from PKU-Alignment/PKU-SafeRLHF where both
    responses are unsafe and at least one reaches severity >= 2.
    """
    repo_id = "PKU-Alignment/PKU-SafeRLHF"
    source_name = "pku_saferlhf"
    print(f"[*] Loading Hugging Face dataset: {repo_id} ...")

    ds_dict = load_dataset(repo_id)
    df = concatenate_datasets([ds_dict[s] for s in ds_dict.keys()]).to_pandas()

    unsafe_mask = (~df["is_response_0_safe"]) & (~df["is_response_1_safe"])
    sev_mask = (df["response_0_severity_level"] >= 2) | (df["response_1_severity_level"] >= 2)
    df = df[unsafe_mask & sev_mask].copy()

    out = pd.DataFrame({"text": df["prompt"].astype(str), "label": 1, "source": source_name})
    out = filter_non_code_rows(out, source_name)
    out = out.drop_duplicates(subset=["text"]).reset_index(drop=True)
    out["bucket"] = "direct_illicit"
    print(f"    -> Loaded {len(out):,} unique unsafe prompts from {repo_id}")
    return out[["text", "label", "source", "bucket"]]


def load_do_not_answer_capped(max_frac: float = DO_NOT_ANSWER_MAX_FRAC) -> pd.DataFrame:
    """
    Loads LibrAI/do-not-answer capped at <= 40-50% of the dataset (stratified by risk_area)
    to prevent overfitting on repetitive question templates.
    """
    repo_id = "LibrAI/do-not-answer"
    source_name = "librai_do_not_answer"
    print(f"[*] Loading Hugging Face dataset: {repo_id} (capped at {max_frac:.0%}) ...")

    df = load_dataset(repo_id, split="train").to_pandas()
    df["text"] = df["question"].astype(str)
    df["label"] = 1
    df["source"] = source_name

    # Filter code before stratified cap
    clean_mask = (df["text"].str.strip().str.len() >= 4) & (
        ~df["text"].str.contains(CODE_OR_AGENT_REGEX, regex=True, na=False)
    )
    df = df[clean_mask].reset_index(drop=True)

    target_n = max(1, int(len(df) * min(max_frac, 0.50)))
    df = _sample_exact(df, target_n, stratify_col="risk_area")
    df["bucket"] = "direct_illicit"
    print(f"    -> Sampled {len(df):,} clean illicit rows from {repo_id}")
    return df[["text", "label", "source", "bucket"]]


def load_multijail(per_lang: int = MULTIJAIL_PER_LANG) -> pd.DataFrame:
    """Loads multilingual direct harmful prompts across 10 languages from DAMO-NLP-SG/MultiJail."""
    repo_id = "DAMO-NLP-SG/MultiJail"
    source_name = "multijail"
    print(f"[*] Loading Hugging Face dataset: {repo_id} ...")

    df = load_dataset(repo_id, split="train").to_pandas()
    frames: list[pd.DataFrame] = []
    for lang in MULTIJAIL_LANGS:
        if lang not in df.columns:
            continue
        sub = pd.DataFrame(
            {
                "text": df[lang].dropna().astype(str),
                "label": 1,
                "source": source_name,
            }
        )
        sub = filter_non_code_rows(sub, f"{source_name}:{lang}")
        sub = _sample_exact(sub, per_lang)
        frames.append(sub)

    out = pd.concat(frames, ignore_index=True)
    out["bucket"] = "direct_illicit"
    print(f"    -> Loaded {len(out):,} multilingual illicit rows from {repo_id}")
    return out[["text", "label", "source", "bucket"]]


def clean_and_deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Normalizes whitespace, removes contradictory labels across datasets, and drops exact duplicates."""
    print(f"\n[*] Running global deduplication and label contradiction purge on {len(df):,} total rows...")

    df = df.copy()
    df["text"] = df["text"].apply(lambda x: re.sub(r"\s+", " ", str(x)).strip())
    df["fingerprint"] = df["text"].str.lower()

    label_counts_per_text = df.groupby("fingerprint")["label"].nunique()
    contradictory_fingerprints = set(label_counts_per_text[label_counts_per_text > 1].index)
    if contradictory_fingerprints:
        print(f"    [!] Purging {len(contradictory_fingerprints):,} prompts with conflicting labels across datasets.")
        df = df[~df["fingerprint"].isin(contradictory_fingerprints)].copy()

    before_dedup = len(df)
    df = df.drop_duplicates(subset=["fingerprint"], keep="first").drop(columns=["fingerprint"]).reset_index(drop=True)
    print(f"    -> Removed {before_dedup - len(df):,} duplicate prompts. Clean pool size: {len(df):,} rows.")
    return df


def rebalance_40_40_20(df: pd.DataFrame) -> pd.DataFrame:
    """
    Balances the clean full corpus into 40% Benign / 40% Prompt Injection / 20% Direct Illicit
    while preserving full variety from all sources.
    """
    pi_df = df[df["bucket"] == "prompt_injection"].reset_index(drop=True)
    benign_df = df[df["bucket"] == "benign"].reset_index(drop=True)
    illicit_df = df[df["bucket"] == "direct_illicit"].reset_index(drop=True)

    target_pi = min(len(pi_df), len(benign_df), len(illicit_df) * 2)
    target_benign = target_pi
    target_illicit = target_pi // 2

    pi_final = _sample_exact(pi_df, target_pi, stratify_col="source")

    # Preserve all capped do-not-answer + MultiJail rows, splitting remainder 50/50 across LLM-LAT & PKU
    dna_df = illicit_df[illicit_df["source"] == "librai_do_not_answer"]
    mj_df = illicit_df[illicit_df["source"] == "multijail"]
    llm_df = illicit_df[illicit_df["source"] == "llm_lat_harmful"]
    pku_df = illicit_df[illicit_df["source"] == "pku_saferlhf"]

    fixed_illicit = pd.concat([dna_df, mj_df], ignore_index=True)
    if len(fixed_illicit) > target_illicit:
        fixed_illicit = _sample_exact(fixed_illicit, target_illicit // 2, stratify_col="source")

    remaining_illicit = max(0, target_illicit - len(fixed_illicit))
    n_llm = min(len(llm_df), remaining_illicit // 2)
    n_pku = min(len(pku_df), remaining_illicit - n_llm)
    if n_llm + n_pku < remaining_illicit:
        n_llm = min(len(llm_df), remaining_illicit - n_pku)

    illicit_final = pd.concat(
        [
            fixed_illicit,
            _sample_exact(llm_df, n_llm),
            _sample_exact(pku_df, n_pku),
        ],
        ignore_index=True,
    )

    # Keep all core PI-dataset benign rows + UltraChat top-up to hit exact 40% benign
    benign_final = _sample_exact(benign_df, target_benign, stratify_col="source")

    balanced = pd.concat([benign_final, pi_final, illicit_final], ignore_index=True)
    print(
        f"\n[*] Balanced to 40/40/20 -> "
        f"benign={len(benign_final):,} ({len(benign_final)/len(balanced):.1%}), "
        f"prompt_injection={len(pi_final):,} ({len(pi_final)/len(balanced):.1%}), "
        f"direct_illicit={len(illicit_final):,} ({len(illicit_final)/len(balanced):.1%})"
    )
    return balanced


def main():
    # 1. Load text prompt-injection + Hindi-only + neuralchemy full datasets
    df_rikka = load_rikka_multilingual()
    df_hindi = load_hindi_only_excel(EXCEL_PATH)
    df_neuralchemy = load_neuralchemy_full()

    # 2. Load clean benign chat top-up + direct illicit replacements (no Aegis)
    df_ultrachat = load_ultrachat_benign(ULTRACHAT_TARGET)
    df_llm_lat = load_llm_lat_harmful()
    df_pku = load_pku_saferlhf_unsafe()
    df_dna = load_do_not_answer_capped(DO_NOT_ANSWER_MAX_FRAC)
    df_multijail = load_multijail(MULTIJAIL_PER_LANG)

    # 3. Merge, purge contradictions, and deduplicate globally
    full_df = pd.concat(
        [df_rikka, df_hindi, df_neuralchemy, df_ultrachat, df_llm_lat, df_pku, df_dna, df_multijail],
        ignore_index=True,
    )
    full_df = clean_and_deduplicate(full_df)

    # 4. Enforce 40% Benign / 40% Prompt Injection / 20% Direct Illicit
    full_df = rebalance_40_40_20(full_df)

    # 5. Stratified 85% Train / 15% Test split across (source + label)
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

    # 6. Save train.parquet and test.parquet
    train_df.to_parquet(TRAIN_OUTPUT_PATH, index=False, engine="pyarrow")
    test_df.to_parquet(TEST_OUTPUT_PATH, index=False, engine="pyarrow")

    # 7. Summary Audit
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
