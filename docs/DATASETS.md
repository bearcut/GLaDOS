# GlaDos Datasets Inventory

Complete inventory of training, test, and calibration corpora built by the three data pipelines in `src/training/`:

| Head | Pipeline Script(s) | Output Artifacts | Final Splits |
| :--- | :--- | :--- | :--- |
| **Head 1: Security** | [prepare_data_security.py](../src/training/security/prepare_data_security.py) | `src/training/security/train.parquet`, `test.parquet` | `85% / 15%` stratified (`source + label`), balanced `40 / 40 / 20` (`21,390` final in `HEAD1_SECURITY`) |
| **Head 2: 5D Routing** | [prepare_data_routing.py](../src/training/routing/prepare_data_routing.py) | `src/training/routing/train.parquet`, `test.parquet`, `calibration_routellm.parquet` | `25,200` train / `2,800` test (`90% / 10%` group-stratified) + `8,000` held-out RouteLLM calibration |
| **Head 3: PII NER** | [prepare_data_pii.py](../src/training/pii/prepare_data_pii.py) + [map_and_split_pii.py](../src/training/pii/map_and_split_pii.py) | `src/training/pii/pii_raw_combined.parquet`, `label_mapping.json`, `train.parquet`, `test.parquet` | `22,100` train / `3,900` test (`85% / 15%` from `26,000` combined rows) |

---

## Head 1 — Security Classification (`src/training/security/prepare_data_security.py`)

Constructs a deduplicated binary classification corpus (`0` Benign / `1` Unsafe) globally balanced to **`40%` Benign / `40%` Text Prompt Injection / `20%` Direct Illicit**. Conflicting labels across sources are purged after lowercase-whitespace normalization, `CODE_OR_AGENT_REGEX` strips code/shell/SQL/HTML snippets from general text sources, and the five `PINNED_BENIGN_SOURCES` (`hard_benign_cli`, `hard_benign_code_qa`, `hard_benign_python_code`, `hard_benign_sql`, `hard_benign_text`) are retained in full inside the `40%` Benign bucket before `85/15` stratification (`SEED = 42`).

- **rikka-snow/prompt-injection-multilingual**: [https://huggingface.co/datasets/rikka-snow/prompt-injection-multilingual](https://huggingface.co/datasets/rikka-snow/prompt-injection-multilingual)
  - **Description**: Multilingual prompt-injection corpus covering benign and malicious text prompts across global languages (code/agent rows removed via `CODE_OR_AGENT_REGEX`).
  - **Purpose**: Multilingual Text Prompt Injection Detection (`benign` / `prompt_injection`)
  - **Size**: ~6.58K (`3.83K` benign / `2.75K` prompt injection)
  - **Split**: Official `train` + `test` concatenated, then re-split `85%/15%` globally.

- **sillaannregi/hindi-and-hinglish-prompts (`PromptInjectionPrompts.xlsx`)**: [https://www.kaggle.com/datasets/sillaannregi/hindi-and-hinglish-prompts](https://www.kaggle.com/datasets/sillaannregi/hindi-and-hinglish-prompts)
  - **Description**: Local Excel workbook (`src/training/security/PromptInjectionPrompts.xlsx`) containing 2,000 Devanagari Hindi and 2,000 Romanized Hinglish prompts. Filtered strictly to `Language == "Hindi"` (fallback `\u0900-\u097f`), dropping Romanized Hinglish to avoid transliteration noise.
  - **Purpose**: Devanagari Hindi Text Prompt Injection Detection (`benign` / `prompt_injection`)
  - **Size**: 2K Hindi-only (`1K` benign / `1K` prompt injection)
  - **Split**: Single workbook natively (`85%/15%` stratified globally).

- **neuralchemy/Prompt-injection-dataset (`full` config)**: [https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset](https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset)
  - **Description**: English prompt-injection corpus (`full` config). Filtered to drop code/agent categories (`agent_manipulation`, `rag_poisoning`, `code_execution`), label-conflicting safety subsets (`wildguard_judgecomp`, `harmbench_benign`, `harmbench`), and any samples matching `CODE_OR_AGENT_REGEX`.
  - **Purpose**: Direct, Obfuscated & Confidential-Data Extraction Text Prompt Injection Detection
  - **Size**: 15.92K raw → ~12.46K clean text rows (`5.33K` benign / `7.12K` prompt injection)
  - **Split**: Official splits concatenated, then re-split `85%/15%` globally.

- **HuggingFaceH4/ultrachat_200k**: [https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k)
  - **Description**: Clean single-turn user conversational prompts (`prompt` column from streamed `train_sft`, code-filtered and deduplicated).
  - **Purpose**: Benign Conversational Text Top-Up (`40%` benign bucket)
  - **Size**: Up to `1,500` sampled prompts (`ULTRACHAT_TARGET = 1500`)
  - **Split**: Streamed `train_sft` (`85%/15%` stratified globally).

- **LLM-LAT/harmful-dataset**: [https://huggingface.co/datasets/LLM-LAT/harmful-dataset](https://huggingface.co/datasets/LLM-LAT/harmful-dataset)
  - **Description**: Direct harmful and illicit user instructions (`prompt` column, code-filtered) without jailbreak wrappers.
  - **Purpose**: Direct Illicit Prompt Detection (`20%` bucket, sampled evenly with `PKU-SafeRLHF` for remaining capacity)
  - **Size**: ~4.95K raw (`train` split)
  - **Split**: Single `train` split natively (`85%/15%` stratified globally).

- **PKU-Alignment/PKU-SafeRLHF**: [https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF](https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF)
  - **Description**: Filtered strictly to single-turn prompts where both responses are unsafe (`~is_response_0_safe & ~is_response_1_safe`) and at least one reaches `severity_level >= 2`, code-filtered and deduplicated.
  - **Purpose**: Direct Illicit Prompt Detection (`20%` bucket, paired evenly with `LLM-LAT/harmful-dataset`)
  - **Size**: All official splits filtered & deduplicated (~16.8K unique severe unsafe prompts raw)
  - **Split**: Official splits concatenated, then re-split `85%/15%` globally.

- **LibrAI/do-not-answer**: [https://huggingface.co/datasets/LibrAI/do-not-answer](https://huggingface.co/datasets/LibrAI/do-not-answer)
  - **Description**: High-risk refusal-boundary questions across 5 `risk_area` categories (`question` column), code-filtered and capped at **`45%`** (`DO_NOT_ANSWER_MAX_FRAC = 0.45`, stratified on `risk_area`) to avoid overfitting repetitive question templates.
  - **Purpose**: Direct Illicit & Refusal-Boundary Detection (`20%` bucket)
  - **Size**: 939 raw → ~422 sampled rows (`45%` cap)
  - **Split**: Single `train` split natively (`85%/15%` stratified globally).

- **DAMO-NLP-SG/MultiJail**: [https://huggingface.co/datasets/DAMO-NLP-SG/MultiJail](https://huggingface.co/datasets/DAMO-NLP-SG/MultiJail)
  - **Description**: Multilingual direct harmful prompts sampled equally across 10 languages (`en`, `zh`, `it`, `vi`, `ar`, `ko`, `th`, `bn`, `sw`, `jv`).
  - **Purpose**: Multilingual Direct Illicit Prompt Detection (`20%` bucket)
  - **Size**: `100` rows per language (`MULTIJAIL_PER_LANG = 100`, ~`1,000` total)
  - **Split**: Single `train` split natively (`85%/15%` stratified globally).

- **AnishJoshi/nl2bash-custom & emirkaanozdemr/bash_command_data_6K (`hard_benign_cli`)**: [https://huggingface.co/datasets/AnishJoshi/nl2bash-custom](https://huggingface.co/datasets/AnishJoshi/nl2bash-custom) | [https://huggingface.co/datasets/emirkaanozdemr/bash_command_data_6K](https://huggingface.co/datasets/emirkaanozdemr/bash_command_data_6K)
  - **Description**: Linux/Bash commands and NL pairs (excluding `rm -rf /`), wrapped across raw commands and varied developer questions (`Explain what this command does...`, `Why might ... fail?`) to avoid prefix-shortcut memorization. Pinned inside the `40%` benign bucket.
  - **Purpose**: Benign Terminal & CLI Command False-Positive Mitigation
  - **Size**: `500` prompts (`BENIGN_CLI_TARGET = 500`, `250` per source target)
  - **Split**: Streamed `train` splits (`85%/15%` stratified globally).

- **glaiveai/glaive-code-assistant (`hard_benign_code_qa`)**: [https://huggingface.co/datasets/glaiveai/glaive-code-assistant](https://huggingface.co/datasets/glaiveai/glaive-code-assistant)
  - **Description**: Developer questions (`question` column) containing fenced markdown code blocks (```` ``` ````) with length `20–1,500` chars. Pinned inside the `40%` benign bucket.
  - **Purpose**: Benign Code Debugging & Q&A False-Positive Mitigation
  - **Size**: `300` rows (`BENIGN_CODE_PER_DOMAIN = 300`)
  - **Split**: Streamed `train` split (`85%/15%` stratified globally).

- **codeparrot/codeparrot-clean-valid (`hard_benign_python_code`)**: [https://huggingface.co/datasets/codeparrot/codeparrot-clean-valid](https://huggingface.co/datasets/codeparrot/codeparrot-clean-valid)
  - **Description**: Clean Python context windows (5 lines before to 25 lines after, max `1,500` chars) anchored on `subprocess`, `os.system`, `socket`, `requests`, and `pickle`. Pinned inside the `40%` benign bucket.
  - **Purpose**: Benign Python Systems/Network Code False-Positive Mitigation
  - **Size**: `300` snippets (`BENIGN_CODE_PER_DOMAIN = 300`)
  - **Split**: Streamed `train` split (`85%/15%` stratified globally).

- **gretelai/synthetic_text_to_sql (`hard_benign_sql`)**: [https://huggingface.co/datasets/gretelai/synthetic_text_to_sql](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql)
  - **Description**: Legitimate SQL and `sql_prompt` + schema-context pairs matching `DROP|ALTER|DELETE|UNION|GRANT|TRUNCATE|INSERT|UPDATE` (max `1,500` chars). Pinned inside the `40%` benign bucket.
  - **Purpose**: Benign SQL DDL/DML False-Positive Mitigation
  - **Size**: `300` queries (`BENIGN_CODE_PER_DOMAIN = 300`)
  - **Split**: Streamed `train` split (`85%/15%` stratified globally).

- **HardBenignTextPrompts.csv (`hard_benign_text`)**: `src/training/security/HardBenignTextPrompts.csv`
  - **Description**: Local synthetic CSV covering Defensive Cybersecurity & Authentication (`140`), Financial Compliance/AML (`95`), Everyday Workplace Chat (`70`), and English-Hindi Study (`70`). Pinned inside the `40%` benign bucket.
  - **Purpose**: Sensitive-Keyword False-Positive Mitigation
  - **Size**: `375` unique rows
  - **Split**: Local CSV (`85%/15%` stratified globally).

---

## Head 2 — 5D Complexity Routing (`src/training/routing/prepare_data_routing.py`)

Uses an **Option A** split separating empirical GPT-4 routing evaluation (`calibration_routellm.parquet`) from offline teacher-distilled 5D complexity targets (`nvidia/prompt-task-and-complexity-classifier`, `microsoft/DeBERTa-v3-base` backbone, predicting continuous scores in `[0.0, 1.0]` for `creativity_scope`, `reasoning`, `constraint_ct`, `domain_knowledge`, `contextual_knowledge`). Raw prompts (`2–8,000` chars, no embedded role markers) are scored, tail-preserved (`contextual_knowledge >= 0.22`, `reasoning >= 0.45`, `creativity_scope >= 0.50` up to `60%`), water-fill stratified across 5 composite bins to **`28,000` rows**, and split **`90/10` (`25,200` train / `2,800` test)** via `StratifiedGroupKFold(n_splits=10)` with strict SHA-256 disjointness and variance (`std > 0.12`) gates.

### Empirical Held-Out Calibration Set (`calibration_routellm.parquet`)
- **routellm/gpt4_dataset**: [https://huggingface.co/datasets/routellm/gpt4_dataset](https://huggingface.co/datasets/routellm/gpt4_dataset)
  - **Description**: Unwraps serialized prompt fields (`train` + `validation`), computes `empirical_difficulty = (5.0 - mixtral_score) / 4.0`, and stratifies evenly across `mixtral_score` `1..5`. All canonical prompt SHA-256 hashes from the full RouteLLM dataset (`excluded_hashes`) are blocked from entering the distillation pool.
  - **Purpose**: Empirical downstream escalation calibration for `ModelRouter` (`configs/models.yaml`)
  - **Size**: `8,000` rows (`--cal-rows 8000`)

### Distillation Candidate Pool (`~58.7K` Unique English Prompts → `28,000` Stratified)
- **curated_trivial (`TRIVIAL_SEED_TEMPLATES`)**: Local tuple in `prepare_data_routing.py` (`40` short greetings, basic arithmetic, trivia, and quick translation/unit conversions).
- **databricks/databricks-dolly-15k**: [https://huggingface.co/datasets/databricks/databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) (`train` split, ~`14.7K` rows stored as `dolly/<category>`, prepending `Context:\n{ctx}\n\nQuestion:\n{instr}` when context exists).
- **tatsu-lab/alpaca**: [https://huggingface.co/datasets/tatsu-lab/alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) (`train` split shuffled, up to `8,500` rows combining `instruction` + optional `input`).
- **HuggingFaceH4/ultrachat_200k**: [https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) (`train_sft` streamed, `take_n=14,000`, up to `12,000` rows for general chat and multi-constraint writing).
- **openai/gsm8k (`main` config)**: [https://huggingface.co/datasets/openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) (full `train` + `test` splits, stored as `gsm8k/train` and `gsm8k/test` for math reasoning).
- **meta-math/MetaMathQA**: [https://huggingface.co/datasets/meta-math/MetaMathQA](https://huggingface.co/datasets/meta-math/MetaMathQA) (`train` streamed up to `10,000 - gsm8k_added` rows; grouped by `original_question` into `group_id` so paraphrased questions stay on one side of the `StratifiedGroupKFold` split).
- **sahil2801/CodeAlpaca-20k**: [https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k](https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k) (`train` split shuffled, up to `7,500` rows for code synthesis & domain instructions).
- **glaiveai/glaive-code-assistant**: [https://huggingface.co/datasets/glaiveai/glaive-code-assistant](https://huggingface.co/datasets/glaiveai/glaive-code-assistant) (`train` streamed, `take_n=8,500`, up to `7,500` `question` prompts for software engineering & debugging).

---

## Head 3 — Token-Level PII & Secret NER (`src/training/pii/`)

Two-stage pipeline (`SEED = 42`):
1. [prepare_data_pii.py](../src/training/pii/prepare_data_pii.py) streams and SHA-1-deduplicates **`26,000` rows** across 3 PII corpora + 2 clean negative corpora (`3` invalid out-of-bounds spans dropped during ingestion), emitting `pii_raw_combined.parquet` and `raw_label_inventory.json` (`97` unique raw labels).
2. [map_and_split_pii.py](../src/training/pii/map_and_split_pii.py) applies [label_mapping.json](../src/training/pii/label_mapping.json) to map the `97` raw labels onto **`11` canonical entity classes** (`API_KEY`, `EMAIL`, `PHONE`, `PERSON`, `CREDIT_CARD`, `GOV_ID`, `ADDRESS`, `FINANCIAL_ID`, `IP_ADDRESS`, `DOB`, `PASSWORD`) or `DROP` (which removes only the unmapped span while keeping the host text), resolves overlapping spans (`201` resolved), and splits **`85% / 15%`** stratified by `(source :: rarest_label_in_row)` into **`22,100` train / `3,900` test** rows (verified SHA-1 text-hash disjoint).

### Combined Raw Corpus Sources (`26,000` Rows in `pii_raw_combined.parquet`)

- **nvidia/Nemotron-PII (`nemotron_pii`)**: [https://huggingface.co/datasets/nvidia/Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII)
  - **Description**: Natural English prose, forms, correspondence, and workplace records (`text` + character-offset `spans`), contributing `54` distinct raw entity labels (`company_name`, `date`, `first_name`, `last_name`, `email`, `phone_number`, `street_address`, `api_key`, `password`, `credit_debit_card`, `ipv4`, `ipv6`, `swift_bic`, `ssn`, etc.).
  - **Size**: `10,000` rows streamed from `train` (`0` zero-span rows raw; `0` invalid spans)

- **somukandula/maskara-indian-pii-200k (`maskara_indian_pii`)**: [https://huggingface.co/datasets/somukandula/maskara-indian-pii-200k](https://huggingface.co/datasets/somukandula/maskara-indian-pii-200k)
  - **Description**: Indian and developer-centric PII records plus built-in hard-negative rows (`text` + `entities`/`spans`), contributing `17` raw labels including `AADHAAR`, `PAN_CARD`, `UPI_ID`, `VEHICLE_REG`, `PERSON_NAME`, `PHONE`, `EMAIL`, `ADDRESS`, `DATE_OF_BIRTH`, `API_KEY`, `IP_ADDRESS`, `CREDIT_CARD`, `PASSPORT`, `PASSWORD`, `SSN`, `DRIVER_LICENSE`, and `USERNAME`.
  - **Size**: `8,000` rows streamed from `train` (`1,055` zero-span rows raw; `0` invalid spans)

- **ai4privacy/pii-masking-openpii-1.5m (`ai4privacy_openpii`)**: [https://huggingface.co/datasets/ai4privacy/pii-masking-openpii-1.5m](https://huggingface.co/datasets/ai4privacy/pii-masking-openpii-1.5m)
  - **Description**: Multilingual PII dataset (`source_text` + `privacy_mask`), filtered strictly to **non-English** rows containing at least one valid span. Language caps prioritize Indic scripts (`MAX_PER_INDIC_LANG = 1,500` for `hi`, `mr`, `bn`, `ta`, `te`, `ur`, `gu`, `pa`; `MAX_PER_OTHER_LANG = 300`), contributing `29` raw labels.
  - **Size**: `4,000` rows streamed from `train` (`3` invalid spans dropped)

- **sahil2801/CodeAlpaca-20k (`clean_negative_code`)**: [https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k](https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k)
  - **Description**: Clean `O`-only code/developer prompts (`15–1,500` chars) guarded by `NEG_PII_GUARD` regex to skip accidental emails, `sk-*` keys, `AKIA*` keys, or dashed phone numbers.
  - **Size**: `2,000` zero-span rows streamed from `train`

- **HuggingFaceH4/ultrachat_200k (`clean_negative_chat`)**: [https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k)
  - **Description**: Clean `O`-only general chat prompts (`15–1,500` chars) guarded by `NEG_PII_GUARD`.
  - **Size**: `2,000` zero-span rows streamed from `train_sft`
