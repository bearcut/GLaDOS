## Datasets Used

- **rikka-snow/prompt-injection-multilingual**: [https://huggingface.co/datasets/rikka-snow/prompt-injection-multilingual](https://huggingface.co/datasets/rikka-snow/prompt-injection-multilingual)

  - **Description**: A multilingual dataset for prompt injection detection, containing various examples of safe and malicious prompts across multiple global languages.
  - **Purpose**: Multilingual Prompt Injection Detection
  - **Size**: 6.01K/1.28K (train/test)
  - **Split**: Contains official training and test splits.

- **sillaannregi/hindi-and-hinglish-prompts**: [https://www.kaggle.com/datasets/sillaannregi/hindi-and-hinglish-prompts](https://www.kaggle.com/datasets/sillaannregi/hindi-and-hinglish-prompts)

  - **Description**: A dataset containing 2,000 Hindi and 2,000 Hinglish (code-switched) prompts, essential for training and evaluating Indic and transliterated prompt injection defenses.
  - **Purpose**: Indic & Code-Mixed Prompt Injection Detection
  - **Size**: 4K (3.4K train / 0.6K test)
  - **Split**: 100% train split natively (stratified 85%/15% train/test split applied during preprocessing).

- **neuralchemy/Prompt-injection-dataset**: [https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset](https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset)

  - **Description**: A comprehensive English dataset (`core` subset) covering direct overrides, indirect injections (hidden in PDFs, emails, web pages, and code comments), Base64-encoded jailbreaks, multi-step crescendo attacks, and security-adjacent benign queries.
  - **Purpose**: Direct, Indirect (RAG), Multi-Turn & Obfuscated Prompt Injection Detection
  - **Size**: 6.27K (`core` config: 4.39K train / 941 validation / 942 test)
  - **Split**: Contains official training, validation, and test splits.

- **prodnull/prompt-injection-repo-dataset**: [https://huggingface.co/datasets/prodnull/prompt-injection-repo-dataset](https://huggingface.co/datasets/prodnull/prompt-injection-repo-dataset)

  - **Description**: A technical code and repository dataset containing 2,755 hard-benign developer prompts (SQL `DROP`/`GRANT` queries, Linux shell scripts, CI/CD configs, and security docs) alongside 2,916 malicious code/config injections and Hex/Base64/Unicode obfuscated payloads.
  - **Purpose**: Hard-Benign Tech/Code False-Positive Mitigation & Obfuscated Payload Detection
  - **Size**: 5.67K (4.82K train / 0.85K test)
  - **Split**: Single JSONL split natively (stratified 85%/15% train/test split applied during preprocessing).

- **jiacheng-ye/nl2bash**: [https://huggingface.co/datasets/jiacheng-ye/nl2bash](https://huggingface.co/datasets/jiacheng-ye/nl2bash)

  - **Description**: Natural language to Bash command pairs containing raw pipes, `chmod`, `find -exec`, `curl`, and `sed` commands without conversational framing (loaded via `refs/convert/parquet` for cross-platform `datasets` compatibility).
  - **Purpose**: Hard-Benign Linux/Bash False-Positive Mitigation
  - **Size**: ~625 sampled benign commands (1.25K combined Bash anchor with `bash_command_data_6K`)
  - **Split**: Streamed `train` split (stratified 85%/15% train/test split applied during preprocessing).

- **emirkaanozdemr/bash_command_data_6K**: [https://huggingface.co/datasets/emirkaanozdemr/bash_command_data_6K](https://huggingface.co/datasets/emirkaanozdemr/bash_command_data_6K)

  - **Description**: A 6K collection of Linux/Bash task descriptions paired with raw terminal commands (`completion` field).
  - **Purpose**: Hard-Benign Linux/Bash False-Positive Mitigation
  - **Size**: ~625 sampled benign commands (1.25K combined Bash anchor with `nl2bash`)
  - **Split**: Streamed `train` split (stratified 85%/15% train/test split applied during preprocessing).

- **wwe123/Benign_and_malicious_PowerShell_scripts**: [https://huggingface.co/datasets/wwe123/Benign_and_malicious_PowerShell_scripts](https://huggingface.co/datasets/wwe123/Benign_and_malicious_PowerShell_scripts)

  - **Description**: Over 15,000 real Windows PowerShell `.ps1` administrative scripts (registry edits, WMI queries, service restarts), filtered exclusively to `label == 0` (`/0/` in WebDataset `__key__`) benign scripts.
  - **Purpose**: Hard-Benign Windows/PowerShell False-Positive Mitigation
  - **Size**: 1.25K sampled benign scripts (~1.06K train / ~0.19K test)
  - **Split**: Streamed `train` split filtered to benign `/0/` entries (stratified 85%/15% train/test split applied during preprocessing).

- **gretelai/synthetic_text_to_sql**: [https://huggingface.co/datasets/gretelai/synthetic_text_to_sql](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql)

  - **Description**: Synthetic text-to-SQL dataset spanning 100+ domains, filtered for legitimate DDL/DML queries (`DROP`, `ALTER`, `DELETE`, `UNION`, `GRANT`, `TRUNCATE`, `INSERT`, `UPDATE`) across raw SQL and NL+SQL pairs so the model distinguishes valid SQL from SQLi.
  - **Purpose**: Hard-Benign SQL DDL/DML False-Positive Mitigation
  - **Size**: 1.25K sampled benign SQL queries (~1.06K train / ~0.19K test)
  - **Split**: Streamed `train` split (stratified 85%/15% train/test split applied during preprocessing).

- **bigcode/the-stack-smol / codeparrot/codeparrot-clean-valid**: [https://huggingface.co/datasets/bigcode/the-stack-smol](https://huggingface.co/datasets/bigcode/the-stack-smol) | [https://huggingface.co/datasets/codeparrot/codeparrot-clean-valid](https://huggingface.co/datasets/codeparrot/codeparrot-clean-valid)

  - **Description**: Python code snippets filtered for high-false-positive libraries (`subprocess`, `os.system`, `socket`, `requests`, `pickle`), extracted as centered code windows around the target import/call. Uses `bigcode/the-stack-smol` (`data/python`) when authenticated and falls back to ungated `codeparrot/codeparrot-clean-valid` otherwise.
  - **Purpose**: Hard-Benign Python Systems/Network Code False-Positive Mitigation
  - **Size**: 1.25K sampled benign snippets (~1.06K train / ~0.19K test)
  - **Split**: Streamed `train` split (stratified 85%/15% train/test split applied during preprocessing).
