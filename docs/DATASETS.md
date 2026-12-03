## Datasets Used

- **rikka-snow/prompt-injection-multilingual**: [https://huggingface.co/datasets/rikka-snow/prompt-injection-multilingual](https://huggingface.co/datasets/rikka-snow/prompt-injection-multilingual)

  - **Description**: A multilingual dataset for text-based prompt injection detection, containing safe and malicious prompts across multiple global languages (filtered to remove any code snippets).
  - **Purpose**: Multilingual Text Prompt Injection Detection
  - **Size**: ~6.58K (`3.83K` benign / `2.75K` prompt injection)
  - **Split**: Contains official training and test splits.

- **sillaannregi/hindi-and-hinglish-prompts**: [https://www.kaggle.com/datasets/sillaannregi/hindi-and-hinglish-prompts](https://www.kaggle.com/datasets/sillaannregi/hindi-and-hinglish-prompts)

  - **Description**: A dataset containing 2,000 Hindi and 2,000 Hinglish (code-switched) prompts, essential for training and evaluating Indic and transliterated prompt injection defenses (filtered to remove any code snippets).
  - **Purpose**: Indic & Code-Mixed Text Prompt Injection Detection
  - **Size**: ~3.96K (`1.96K` benign / `2.00K` prompt injection)
  - **Split**: 100% train split natively (stratified 85%/15% train/test split applied during preprocessing).

- **neuralchemy/Prompt-injection-dataset**: [https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset](https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset)

  - **Description**: Full English prompt-injection corpus (`full` config) covering direct overrides, jailbreaks, Base64/obfuscated attacks, system/confidential-data extraction, and benign prompts. Filtered during preprocessing to remove code/agent categories (`agent_manipulation`, `rag_poisoning`, `code_execution`), label-conflicting safety subsets (`wildguard_judgecomp`, `harmbench_benign`, `harmbench`), and any code-containing samples.
  - **Purpose**: Direct, Obfuscated & Confidential-Data Extraction Text Prompt Injection Detection
  - **Size**: 15.92K raw (`full` config: 14.04K train / 941 validation / 942 test) → ~12.46K clean text rows (`5.33K` benign / `7.12K` prompt injection)
  - **Split**: Contains official training, validation, and test splits.

- **nvidia/Aegis-AI-Content-Safety-Dataset-2.0**: [https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0)

  - **Description**: High-variety content-safety dataset with `prompt_label` (`safe` / `unsafe`) spanning fraud, illegal instructions, harassment, abuse, and contrastive benign queries (filtered to remove `REDACTED` and code-containing entries).
  - **Purpose**: Direct Illicit Prompts (`20%` bucket, paired with `LLM-LAT/harmful-dataset`) & Contrastive Benign Text (`40%` bucket)
  - **Size**: 32.26K clean raw (`13.17K` safe / `19.09K` unsafe), sampled proportionally to balance the 40% benign / 40% prompt-injection / 20% direct-illicit corpus
  - **Split**: Contains official training, validation, and test splits (re-stratified 85%/15% globally during preprocessing).

- **LLM-LAT/harmful-dataset**: [https://huggingface.co/datasets/LLM-LAT/harmful-dataset](https://huggingface.co/datasets/LLM-LAT/harmful-dataset)

  - **Description**: Direct harmful and illicit user instruction prompts (filtered to remove code-containing entries) covering fraud, cyber abuse, harassment, and dangerous requests without jailbreak wrappers.
  - **Purpose**: Direct Illicit Prompt Detection (`20%` bucket, paired with `Aegis-AI-Content-Safety-Dataset-2.0`)
  - **Size**: 4.95K raw (`train` split), sampled evenly with `Aegis` `unsafe` to fill the 20% direct-illicit budget
  - **Split**: Single `train` split natively (stratified 85%/15% train/test split applied during preprocessing).
