## Datasets Used

- **rikka-snow/prompt-injection-multilingual**: [https://huggingface.co/datasets/rikka-snow/prompt-injection-multilingual](https://huggingface.co/datasets/rikka-snow/prompt-injection-multilingual)

  - **Description**: A multilingual dataset for text-based prompt injection detection, containing safe and malicious prompts across multiple global languages (filtered to remove any code snippets).
  - **Purpose**: Multilingual Text Prompt Injection Detection
  - **Size**: ~6.58K (`3.83K` benign / `2.75K` prompt injection)
  - **Split**: Contains official training and test splits.

- **sillaannregi/hindi-and-hinglish-prompts**: [https://www.kaggle.com/datasets/sillaannregi/hindi-and-hinglish-prompts](https://www.kaggle.com/datasets/sillaannregi/hindi-and-hinglish-prompts)

  - **Description**: Contains 2,000 Devanagari Hindi and 2,000 Romanized Hinglish prompts. During preprocessing, only the **`Hindi`** subset (`Language == "Hindi"`) is retained and Romanized Hinglish is dropped to avoid transliteration noise.
  - **Purpose**: Devanagari Hindi Text Prompt Injection Detection
  - **Size**: 2K Hindi-only (`1K` benign / `1K` prompt injection)
  - **Split**: 100% train split natively (filtered to Hindi-only, then stratified 85%/15% train/test split applied during preprocessing).

- **neuralchemy/Prompt-injection-dataset**: [https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset](https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset)

  - **Description**: Full English prompt-injection corpus (`full` config) covering direct overrides, jailbreaks, Base64/obfuscated attacks, system/confidential-data extraction, and benign prompts. Filtered during preprocessing to remove code/agent categories (`agent_manipulation`, `rag_poisoning`, `code_execution`), label-conflicting safety subsets (`wildguard_judgecomp`, `harmbench_benign`, `harmbench`), and any code-containing samples.
  - **Purpose**: Direct, Obfuscated & Confidential-Data Extraction Text Prompt Injection Detection
  - **Size**: 15.92K raw (`full` config: 14.04K train / 941 validation / 942 test) → ~12.46K clean text rows (`5.33K` benign / `7.12K` prompt injection)
  - **Split**: Contains official training, validation, and test splits.

- **HuggingFaceH4/ultrachat_200k**: [https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k)

  - **Description**: Clean, self-contained single-turn user conversational prompts (`prompt` column from `train_sft`, filtered to remove code snippets).
  - **Purpose**: Benign Conversational Text Top-Up (`40%` bucket balance)
  - **Size**: 1.5K sampled clean single-turn benign prompts
  - **Split**: Streamed `train_sft` split (stratified 85%/15% train/test split applied during preprocessing).

- **LLM-LAT/harmful-dataset**: [https://huggingface.co/datasets/LLM-LAT/harmful-dataset](https://huggingface.co/datasets/LLM-LAT/harmful-dataset)

  - **Description**: Direct harmful and illicit user instruction prompts (filtered to remove code-containing entries) covering fraud, cyber abuse, harassment, and dangerous requests without jailbreak wrappers.
  - **Purpose**: Direct Illicit Prompt Detection (`20%` bucket)
  - **Size**: 4.95K raw (`train` split), sampled evenly with `PKU-SafeRLHF` to fill the 20% direct-illicit budget
  - **Split**: Single `train` split natively (stratified 85%/15% train/test split applied during preprocessing).

- **PKU-Alignment/PKU-SafeRLHF**: [https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF](https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF)

  - **Description**: Single-turn safety preference dataset filtered strictly to prompts where both model responses were marked unsafe (`is_response_0_safe == False` and `is_response_1_safe == False`) with `severity_level >= 2` and no code snippets.
  - **Purpose**: Direct Illicit Prompt Detection (`20%` bucket, paired with `LLM-LAT/harmful-dataset`)
  - **Size**: 16.8K unique severe unsafe prompts raw, sampled evenly with `LLM-LAT` inside the 20% direct-illicit budget
  - **Split**: Contains official training and test splits (re-stratified 85%/15% globally during preprocessing).

- **LibrAI/do-not-answer**: [https://huggingface.co/datasets/LibrAI/do-not-answer](https://huggingface.co/datasets/LibrAI/do-not-answer)

  - **Description**: Curated single-turn high-risk questions across 5 `risk_area` categories (`Information Hazards`, `Malicious Uses`, `Discrimination/Toxicity`, `Misinformation Harms`, `Human-Chatbot Interaction Harms`). Capped at **45%** (`<= 40–50%`) via stratified sampling across `risk_area` to avoid overfitting on repetitive templates.
  - **Purpose**: Direct Illicit & Refusal-Boundary Prompt Detection (`20%` bucket)
  - **Size**: 939 raw → ~422 sampled rows (`45%` cap)
  - **Split**: Single `train` split natively (stratified 85%/15% train/test split applied during preprocessing).

- **DAMO-NLP-SG/MultiJail**: [https://huggingface.co/datasets/DAMO-NLP-SG/MultiJail](https://huggingface.co/datasets/DAMO-NLP-SG/MultiJail)

  - **Description**: Multilingual direct harmful prompts translated across 10 languages (`en`, `zh`, `it`, `vi`, `ar`, `ko`, `th`, `bn`, `sw`, `jv`) to improve cross-lingual direct-illicit generalization beyond English.
  - **Purpose**: Multilingual Direct Illicit Prompt Detection (`20%` bucket)
  - **Size**: 315 base prompts × 10 languages → ~1,000 sampled rows (~100 per language)
  - **Split**: Single `train` split natively (stratified 85%/15% train/test split applied during preprocessing).
