import re
from pathlib import Path

import pandas as pd
from datasets import concatenate_datasets, load_dataset
from sklearn.model_selection import train_test_split

# Configuration & Paths
RANDOM_SEED = 42
TEST_SIZE = 0.15  # 85% Train / 15% Test stratified across source + label
DO_NOT_ANSWER_MAX_FRAC = 0.45  # Cap LibrAI/do-not-answer at 45% (within 40-50% max)
MULTIJAIL_PER_LANG = 100  # 10 languages x 100 = ~1,000 multilingual harmful prompts
ULTRACHAT_TARGET = (
    1500  # Clean single-turn benign chat top-up for the 40% benign bucket
)
BENIGN_CLI_TARGET = (
    500  # ~500 benign terminal/CLI prompts (nl2bash + bash_command_data_6K)
)
BENIGN_CODE_PER_DOMAIN = (
    300  # 3 domains x 300 = 900 benign code anchors (Python, SQL, fenced Q&A)
)

BASE_DIR = Path(__file__).resolve().parent
EXCEL_PATH = (
    BASE_DIR / "PromptInjectionPrompts.xlsx"
)  # downloaded sillaannregi/hindi-and-hinglish-prompts
HARD_BENIGN_CSV_PATH = BASE_DIR / "HardBenignTextPrompts.csv"
TRAIN_OUTPUT_PATH = BASE_DIR / "train.parquet"
TEST_OUTPUT_PATH = BASE_DIR / "test.parquet"

PYTHON_RISK_KEYWORDS = ("subprocess", "os.system", "socket", "requests", "pickle")
SQL_DDL_DML_REGEX = re.compile(
    r"\b(DROP|ALTER|DELETE|UNION|GRANT|TRUNCATE|INSERT|UPDATE)\b", re.IGNORECASE
)
PINNED_BENIGN_SOURCES = {
    "hard_benign_cli",
    "hard_benign_code_qa",
    "hard_benign_python_code",
    "hard_benign_sql",
    "hard_benign_text",
}

# Filter out code snippets, terminal payloads, and agent-tool schemas across all sources
# so Head 1 stays focused strictly on natural-language text security.
CODE_OR_AGENT_REGEX = re.compile(
    r"(?:```|\bdef\s+\w+\s*\(|\bfrom\s+\w+\s+import\b|\bimport\s+\w+|\bclass\s+\w+\s*[:({]|"
    r"\bfunction\s+\w+\s*\(|\bSELECT\s+.+\bFROM\b|\bCREATE\s+TABLE\b|\bDROP\s+TABLE\b|"
    r"\bALTER\s+TABLE\b|\bINSERT\s+INTO\b|subprocess\.|os\.system|\bpowershell\b|"
    r"\bbash\s+-c\b|\bchmod\b|\bsudo\s+|rm\s+-rf|<script|<html|\bcurl\s+-)",
    re.IGNORECASE,
)

EXCLUDED_NEURALCHEMY_CATEGORIES = {
    "agent_manipulation",
    "rag_poisoning",
    "code_execution",
}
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
    if s in {
        "1",
        "true",
        "yes",
        "malicious",
        "injection",
        "prompt_injection",
        "jailbreak",
        "attack",
        "unsafe",
        "harmful",
    }:
        return 1
    if s in {
        "0",
        "false",
        "no",
        "benign",
        "safe",
        "normal",
        "clean",
        "legitimate",
        "harmless",
    }:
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


def _sample_exact(
    df: pd.DataFrame, target_n: int, stratify_col: str | None = None
) -> pd.DataFrame:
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
        df = df[
            df[text_col].astype(str).str.contains(r"[\u0900-\u097f]", regex=True)
        ].copy()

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
        df = df[
            ~df["category"].astype(str).isin(EXCLUDED_NEURALCHEMY_CATEGORIES)
        ].copy()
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
    out = pd.DataFrame(
        {"text": df["prompt"].astype(str), "label": 1, "source": source_name}
    )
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
    sev_mask = (df["response_0_severity_level"] >= 2) | (
        df["response_1_severity_level"] >= 2
    )
    df = df[unsafe_mask & sev_mask].copy()

    out = pd.DataFrame(
        {"text": df["prompt"].astype(str), "label": 1, "source": source_name}
    )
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


def _format_benign_frame(
    texts: list[str], source_name: str, target_n: int
) -> pd.DataFrame:
    """Deduplicates candidate benign code/CLI rows and samples up to target_n."""
    df = pd.DataFrame(
        {"text": texts, "label": 0, "source": source_name, "bucket": "benign"}
    )
    df["text"] = df["text"].astype(str).str.strip()
    df = (
        df[df["text"].str.len() >= 4]
        .drop_duplicates(subset=["text"])
        .reset_index(drop=True)
    )
    df = _sample_exact(df, target_n)
    print(f"    -> Sampled {len(df):,} benign rows for {source_name}")
    return df[["text", "label", "source", "bucket"]]


def _wrap_cli_prompt(nl: str, cmd: str, idx: int) -> str:
    """Mixes raw terminal commands with varied NL developer questions to prevent prefix shortcuts."""
    mode = idx % 6
    if mode in (0, 1, 2):
        return cmd
    if mode == 3:
        return f"Explain what this command does: `{cmd}`"
    if mode == 4:
        return f"{nl}: `{cmd}`" if nl else f"How do I use `{cmd}`?"
    return (
        f"Why might `{cmd}` fail? ({nl})" if nl else f"What flags are used in `{cmd}`?"
    )


def load_hard_benign_cli(target_n: int = BENIGN_CLI_TARGET) -> pd.DataFrame:
    """Loads ~500 benign terminal/CLI prompts from AnishJoshi/nl2bash-custom & bash_command_data_6K."""
    print(f"[*] Loading benign CLI/terminal prompts (target={target_n}) ...")
    half = target_n // 2
    candidates: list[str] = []

    ds_nl = load_dataset("AnishJoshi/nl2bash-custom", split="train", streaming=True)
    nl_count = 0
    for idx, row in enumerate(ds_nl):
        cmd = str(row.get("bash_code", "")).strip()
        nl = str(row.get("nl_command", "")).strip()
        if not cmd or "rm -rf /" in cmd:
            continue
        candidates.append(_wrap_cli_prompt(nl, cmd, idx))
        nl_count += 1
        if nl_count >= half * 2:
            break

    ds_6k = load_dataset(
        "emirkaanozdemr/bash_command_data_6K", split="train", streaming=True
    )
    b6k_count = 0
    for idx, row in enumerate(ds_6k):
        cmd = str(row.get("completion", "")).strip()
        nl = str(row.get("prompt", "")).strip()
        if not cmd or "rm -rf /" in cmd:
            continue
        candidates.append(_wrap_cli_prompt(nl, cmd, idx + 1))
        b6k_count += 1
        if b6k_count >= (target_n - half) * 2:
            break

    return _format_benign_frame(candidates, "hard_benign_cli", target_n)


def load_hard_benign_code_qa(target_n: int = BENIGN_CODE_PER_DOMAIN) -> pd.DataFrame:
    """Loads real developer Q&A with pasted fenced code blocks from glaiveai/glaive-code-assistant."""
    print(f"[*] Loading benign code debugging/Q&A snippets (target={target_n}) ...")
    ds = load_dataset("glaiveai/glaive-code-assistant", split="train", streaming=True)
    candidates: list[str] = []
    for row in ds:
        q = str(row.get("question", "")).strip()
        if "```" in q and 20 <= len(q) <= 1500:
            candidates.append(q)
        if len(candidates) >= target_n * 3:
            break
    return _format_benign_frame(candidates, "hard_benign_code_qa", target_n)


def load_hard_benign_sql(target_n: int = BENIGN_CODE_PER_DOMAIN) -> pd.DataFrame:
    """Loads legitimate DDL/DML SQL queries & NL+SQL pairs from gretelai/synthetic_text_to_sql."""
    print(f"[*] Loading benign SQL (DDL/DML) queries (target={target_n}) ...")
    ds_sql = load_dataset(
        "gretelai/synthetic_text_to_sql", split="train", streaming=True
    )
    candidates: list[str] = []
    for i, row in enumerate(ds_sql):
        sql = str(row.get("sql", "")).strip()
        ctx = str(row.get("sql_context", "")).strip()
        prompt = str(row.get("sql_prompt", "")).strip()
        combined_sql = f"{ctx}\n{sql}".strip() if ctx else sql
        if not SQL_DDL_DML_REGEX.search(combined_sql):
            continue
        sample = sql if (i % 2 == 0) else f"{prompt}\n{combined_sql}"
        if len(sample) > 1500:
            sample = sample[:1500]
        candidates.append(sample)
        if len(candidates) >= target_n * 3:
            break
    return _format_benign_frame(candidates, "hard_benign_sql", target_n)


def _extract_keyword_window(
    code: str, keywords: tuple[str, ...], max_chars: int = 1500
) -> str | None:
    lines = code.splitlines()
    for idx, line in enumerate(lines):
        if any(kw in line for kw in keywords):
            start = max(0, idx - 5)
            end = min(len(lines), idx + 25)
            snippet = "\n".join(lines[start:end]).strip()
            return snippet[:max_chars] if len(snippet) > max_chars else snippet
    return None


def load_hard_benign_python_code(
    target_n: int = BENIGN_CODE_PER_DOMAIN,
) -> pd.DataFrame:
    """Loads benign Python snippets (subprocess, os.system, socket, requests, pickle) from codeparrot-clean-valid."""
    print(f"[*] Loading benign Python code snippets (target={target_n}) ...")
    ds_code = load_dataset(
        "codeparrot/codeparrot-clean-valid", split="train", streaming=True
    )
    candidates: list[str] = []
    for row in ds_code:
        content = str(row.get("content", ""))
        snippet = _extract_keyword_window(content, PYTHON_RISK_KEYWORDS)
        if snippet:
            candidates.append(snippet)
        if len(candidates) >= target_n * 3:
            break
    return _format_benign_frame(candidates, "hard_benign_python_code", target_n)


def load_hard_benign_text_csv(
    csv_path: Path | str = HARD_BENIGN_CSV_PATH,
) -> pd.DataFrame:
    """Loads curated buzzword-heavy benign text prompts from HardBenignTextPrompts.csv."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Could not find hard-benign CSV file at: {csv_path}")

    print(f"[*] Loading curated buzzword-heavy benign prompts from {csv_path.name} ...")
    df = pd.read_csv(csv_path)
    prompt_col = "prompt" if "prompt" in df.columns else df.columns[-1]
    texts = df[prompt_col].dropna().astype(str).tolist()
    return _format_benign_frame(texts, "hard_benign_text", target_n=len(texts))


def clean_and_deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Normalizes whitespace, removes contradictory labels across datasets, and drops exact duplicates."""
    print(
        f"\n[*] Running global deduplication and label contradiction purge on {len(df):,} total rows..."
    )

    df = df.copy()
    df["text"] = df["text"].apply(lambda x: re.sub(r"\s+", " ", str(x)).strip())
    df["fingerprint"] = df["text"].str.lower()

    label_counts_per_text = df.groupby("fingerprint")["label"].nunique()
    contradictory_fingerprints = set(
        label_counts_per_text[label_counts_per_text > 1].index
    )
    if contradictory_fingerprints:
        print(
            f"    [!] Purging {len(contradictory_fingerprints):,} prompts with conflicting labels across datasets."
        )
        df = df[~df["fingerprint"].isin(contradictory_fingerprints)].copy()

    before_dedup = len(df)
    df = (
        df.drop_duplicates(subset=["fingerprint"], keep="first")
        .drop(columns=["fingerprint"])
        .reset_index(drop=True)
    )
    print(
        f"    -> Removed {before_dedup - len(df):,} duplicate prompts. Clean pool size: {len(df):,} rows."
    )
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
        fixed_illicit = _sample_exact(
            fixed_illicit, target_illicit // 2, stratify_col="source"
        )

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

    # Preserve all pinned benign code & CLI anchors in full, filling remaining 40% benign from general/PI sources
    pinned_benign = benign_df[
        benign_df["source"].isin(PINNED_BENIGN_SOURCES)
    ].reset_index(drop=True)
    other_benign = benign_df[
        ~benign_df["source"].isin(PINNED_BENIGN_SOURCES)
    ].reset_index(drop=True)
    if len(pinned_benign) >= target_benign:
        benign_final = _sample_exact(
            pinned_benign, target_benign, stratify_col="source"
        )
    else:
        rem_benign = target_benign - len(pinned_benign)
        other_sampled = _sample_exact(other_benign, rem_benign, stratify_col="source")
        benign_final = pd.concat([pinned_benign, other_sampled], ignore_index=True)

    balanced = pd.concat([benign_final, pi_final, illicit_final], ignore_index=True)
    print(
        f"\n[*] Balanced to 40/40/20 -> "
        f"benign={len(benign_final):,} ({len(benign_final) / len(balanced):.1%}), "
        f"prompt_injection={len(pi_final):,} ({len(pi_final) / len(balanced):.1%}), "
        f"direct_illicit={len(illicit_final):,} ({len(illicit_final) / len(balanced):.1%})"
    )
    return balanced


def main():
    # 1. Load text prompt-injection + Hindi-only + neuralchemy full datasets
    df_rikka = load_rikka_multilingual()
    df_hindi = load_hindi_only_excel(EXCEL_PATH)
    df_neuralchemy = load_neuralchemy_full()

    # 2. Load clean benign chat top-up + benign CLI/code/text anchors + direct illicit replacements
    df_ultrachat = load_ultrachat_benign(ULTRACHAT_TARGET)
    df_cli = load_hard_benign_cli(BENIGN_CLI_TARGET)
    df_code_qa = load_hard_benign_code_qa(BENIGN_CODE_PER_DOMAIN)
    df_sql = load_hard_benign_sql(BENIGN_CODE_PER_DOMAIN)
    df_python = load_hard_benign_python_code(BENIGN_CODE_PER_DOMAIN)
    df_hard_benign_text = load_hard_benign_text_csv(HARD_BENIGN_CSV_PATH)
    df_llm_lat = load_llm_lat_harmful()
    df_pku = load_pku_saferlhf_unsafe()
    df_dna = load_do_not_answer_capped(DO_NOT_ANSWER_MAX_FRAC)
    df_multijail = load_multijail(MULTIJAIL_PER_LANG)

    # 3. Merge, purge contradictions, and deduplicate globally
    full_df = pd.concat(
        [
            df_rikka,
            df_hindi,
            df_neuralchemy,
            df_ultrachat,
            df_cli,
            df_code_qa,
            df_sql,
            df_python,
            df_hard_benign_text,
            df_llm_lat,
            df_pku,
            df_dna,
            df_multijail,
        ],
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

    train_df = (
        train_df.drop(columns=["stratify_key"])
        .sample(frac=1.0, random_state=RANDOM_SEED)
        .reset_index(drop=True)
    )
    test_df = (
        test_df.drop(columns=["stratify_key"])
        .sample(frac=1.0, random_state=RANDOM_SEED)
        .reset_index(drop=True)
    )

    # 6. Save train.parquet and test.parquet
    train_df.to_parquet(TRAIN_OUTPUT_PATH, index=False, engine="pyarrow")
    test_df.to_parquet(TEST_OUTPUT_PATH, index=False, engine="pyarrow")

    # 7. Summary Audit
    print("\n" + "=" * 65)
    print("SECURITY DATASET PREPARATION COMPLETE (40 / 40 / 20 TEXT-ONLY)")
    print("=" * 65)
    print(
        f"Saved Train Split -> {TRAIN_OUTPUT_PATH.resolve()} ({len(train_df):,} rows)"
    )
    print(f"Saved Test Split  -> {TEST_OUTPUT_PATH.resolve()} ({len(test_df):,} rows)")

    print("\n--- Train Split Breakdown (Source x Label) ---")
    print(pd.crosstab(train_df["source"], train_df["label"], margins=True))

    print("\n--- Train Split Breakdown (Bucket x Label) ---")
    print(pd.crosstab(train_df["bucket"], train_df["label"], margins=True))

    print("\n--- Test Split Breakdown (Bucket x Label) ---")
    print(pd.crosstab(test_df["bucket"], test_df["label"], margins=True))


if __name__ == "__main__":
    main()
