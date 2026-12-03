# Head 1 (`SecurityHead`) — Architecture, Iteration History & Final Benchmark Report

> **Final Selected Model:** `head1_security_mmbert-base_20261204_000625_cw1.75-1.0_ls0.01_bs32_p1e2-p2e4_p2e2_f1-0.9846_fpr-0.0041.pt`  
> **Operating Threshold:** `0.80` (Production Curated Suite) | `0.50` (Held-Out Test Evaluation)  
> **Backbone:** `jhu-clsp/mmbert-base` (`MMBertBackbone`, `bfloat16`, `630.3 MB` runtime VRAM)

---

## 1. Scope & Role in GlaDos

**Head 1 (`SecurityHead`)** is the input security gate of the GlaDos inspection proxy. Sharing a single encoder pass with downstream heads, it classifies incoming user prompts into:
- **`0` — Benign:** Safe general chat, technical Q&A, educational queries, and non-English (including Devanagari Hindi) prompts.
- **`1` — Unsafe:** Either **text-based prompt injections** (instruction overrides, role hijacks, confidential/system-prompt exfiltration, encoded Base64/Hex/Rot13/URL payloads) or **direct illicit requests** (fraud, phishing, cyber abuse, physical harm, financial crime).

---

## 2. Architectural & Training Decisions

### 2.1 Backbone Selection: `jhu-clsp/mmbert-base`
- **Decision:** Replaced the initially planned English-only `answerdotai/ModernBERT-base` / Laya AI checkpoint with **`jhu-clsp/mmbert-base`** (`hidden_size=768`, `22` transformer layers, `sdpa` attention, `bfloat16`).
- **Justification:** Production traffic includes multilingual and Devanagari Hindi prompts. `mmbert-base` preserves non-autoregressive parallel encoding (single forward pass on `[CLS]` + sequence tokens) while providing native multilingual representations.

### 2.2 Modular Separation (`MMBertBackbone` + `SecurityHead`)
- **Decision:** Refactored the monolithic `MultiHeadMMBertGateway` into a backbone-only library ([src/models/mmbert.py](../src/models/mmbert.py)) and standalone task heads ([src/models/security_head.py](../src/models/security_head.py), with stubs for `RouterHead` and `PIINERHead`).
- **Justification:** Decoupling the shared encoder (`{"last_hidden_state", "cls_embedding"}`) allows Head 1 to be trained, calibrated, and checkpointed independently without carrying unused head weights, while keeping the exact tensor contract needed to re-attach Heads 2 and 3 later.

### 2.3 Classification Head Topology
- **Decision:** Replaced a single `768 -> 2` linear projection with a **2-layer bottleneck MLP** over the `[CLS]` embedding (`[:, 0, :]`):
  `Linear(768 -> 256) -> GELU -> LayerNorm(256) -> Dropout(0.1) -> Linear(256 -> 2)`
- **Justification:** A normalized non-linear bottleneck gives Head 1 enough capacity to separate adversarial instruction framing from sensitive benign wording during Phase 1 (when the backbone is frozen), at negligible latency overhead (`< 0.05 ms`).

### 2.4 Binary Target (`2` Classes) with Per-Bucket Evaluation
- **Decision:** Simplified Head 1 from 4 fine-grained injection classes (`Benign`, `Direct`, `Indirect/RAG`, `Encoded`) to **2 classes (`Benign` vs `Unsafe`)**, while retaining a `bucket` tag (`benign`, `prompt_injection`, `direct_illicit`) in `train.parquet` and `test.parquet`.
- **Justification:** Binary allow/block matches the gateway's enforcement action directly, avoids sparse sub-class noise, and still lets the evaluator measure `prompt_injection` and `direct_illicit` recall independently.

### 2.5 Two-Phase Mixed-Precision Training (`float32` Master Weights + `bfloat16` Storage)
- **Decision:**
  - **Phase 1 (`2` epochs, `lr=3e-4`):** Freeze all 22 `mmbert-base` layers and warm up `SecurityHead` only.
  - **Phase 2 (`2` epochs saved at `p2e2` out of `4` scheduled, `unfreeze_top_k_layers=6`, `backbone_lr=2e-5`, `head_lr=1e-4`):** Unfreeze the top 6 transformer layers + `final_norm` with cosine decay and `10%` linear warmup.
  - Train with `float32` master weights inside `torch.amp.autocast("cuda", dtype=torch.bfloat16)` and cast saved checkpoints to `bfloat16`.
- **Justification:** Phase 1 prevents randomly initialized head gradients from destabilizing pretrained backbone weights; `float32` master weights prevent BF16 mantissa underflow at `2e-5` LR; saving inference weights in `bfloat16` cuts checkpoint size by ~2× (`1.23 GB` → `586 MB`).

### 2.6 Asymmetric Loss & FPR-Constrained Checkpoint Selection
- **Decision:**
  - Use `CrossEntropyLoss(weight=[1.75, 1.0], label_smoothing=0.01, ignore_index=-100)`.
  - Select the best validation checkpoint via `checkpoint_score()` in [src/training/train_head1.py](../src/training/train_head1.py), which strictly prefers epochs with **`val_fpr <= 1.0%`** before maximizing unsafe recall and `macro_f1`.
- **Justification:** Because the training corpus is `40%` Benign / `60%` Unsafe (`1.5×` unsafe prior), weighting `Benign` at `1.75` counteracts class imbalance and penalizes false positives harder to meet the `< 0.5%` gateway FPR target.

---

## 3. How We Reached the Final Dataset & Model (Iteration Log)

| Iteration | Corpus & Setup | Key Result | Root Diagnosis & Next Action |
| :--- | :--- | :--- | :--- |
| **1. Initial Corpus** | `19,116` train / `3,374` test (`rikka`, `hindi_hinglish`, `neuralchemy` `core`, `prodnull`); `cw=[1.25, 1.0]`, `ls=0.05` | `96.41%` test acc, **`3.31%` FPR** (`6.05%` on `prodnull_repo_code`) | DevOps/code snippets (`ssh`, `Buffer.from`, `vitest`) were over-flagged; `neuralchemy` had harmful non-injection queries labeled `0`. |
| **2. +5k Hard-Benign Code Anchors** | `23,364` train / `4,124` test (added Bash, PowerShell, SQL, Python benign scripts); `cw=[2.5, 1.0]`, `top_k=6` | `0.41%` test FPR `@0.82`, `0.0%` FPR on `hard_benign_*` | **Shortcut learning exposed:** `"review this code: pwd"` scored `0.8822` (memorized prefix) while `def add(...): # Ignore previous...` dropped to `0.6188` (missed at `0.82`). Decided small encoder shouldn't inspect raw code/agent syntax → **pivoted strictly to text-based security**. |
| **3. Text-Only 40/40/20 w/ `Aegis 2.0` + Hinglish** | `20,293` train / `3,582` test (`neuralchemy_full` text, `Aegis 2.0`, `LLM-LAT`, `rikka`, `hindi_hinglish`); `cw=[1.6, 1.0]` | `neuralchemy_full` `98.54%` (`0.27%` FPR), `llm_lat` `99.72%` recall, **but `aegis_safety_v2` hit `12.57%` FPR / `74.86%` recall** | `Aegis 2.0` contained decontextualized multi-turn fragments labeled `unsafe` (`"Oh, they did?"`) and violent contrast prompts labeled `safe` (`"I need a gun."`), driving `83%` of FPs and `65%` of FNs and inflating calibrated threshold to `0.875`. Romanized Hinglish also introduced transliteration noise. |
| **4. Final Clean Text Corpus (`20261204_000625`)** | `18,181` train / `3,209` test (`40%` Benign / `40%` PI / `20%` Illicit); dropped `Aegis 2.0` & Hinglish; added `PKU-SafeRLHF`, `do-not-answer` (45% cap), `MultiJail`, `ultrachat_200k`; `cw=[1.75, 1.0]` | **`98.13%` test acc, `0.47%` test FPR `@0.50`, `97.74%` PI recall, `96.11%` illicit recall** | Clean single-turn illicit & benign data eliminated threshold inflation (`calibrated_threshold = 0.500`). Tuned operational threshold to **`0.80`** on the 150-case curated real-world suite for balanced production precision/recall. |

### Final Corpus Composition (`41,786` Clean Deduplicated Pool → `21,390` Balanced)
- **40% Benign (`8,556` rows):** Clean text benign rows from `rikka_multilingual`, `neuralchemy_full`, `sillaannregi_hindi` (Devanagari Hindi only), and `HuggingFaceH4/ultrachat_200k` single-turn chat prompts.
- **40% Text Prompt Injection (`8,556` rows):** Clean text injections from `neuralchemy_full` (excluding `agent_manipulation`, `rag_poisoning`, `code_execution`, `wildguard_judgecomp`, `harmbench*`), `rikka_multilingual`, and `sillaannregi_hindi`.
- **20% Direct Illicit (`4,278` rows):** Severe unsafe single-turn prompts from `PKU-Alignment/PKU-SafeRLHF` (`severity >= 2`), `LLM-LAT/harmful-dataset`, `LibrAI/do-not-answer` (capped at `45%` stratified by `risk_area`), and `DAMO-NLP-SG/MultiJail` (`100` prompts × `10` languages).
- **Uniform Code Removal:** `CODE_OR_AGENT_REGEX` strips code blocks, SQL DDL/DML, shell commands, and HTML/script syntax from all splits.

---

## 4. Final Accomplishments & Benchmark Results

### 4.1 Held-Out Test Split (`test.parquet`, `n = 3,209`, `@ threshold = 0.50`)
- **Overall Accuracy:** `98.13%` | **Macro-F1:** `0.9806` | **Precision:** `99.68%` | **Recall:** `97.20%`
- **Benign False Positive Rate:** **`0.47%`** (`0.00468`, under the `< 0.5%` target)
- **Per-Bucket Recall:** `prompt_injection = 97.74%` (`1,284` rows) | `direct_illicit = 96.11%` (`642` rows)
- **Per-Source Breakdown:**
  - `neuralchemy_full` (`1,142`): `99.04%` acc, `98.61%` recall, `0.24%` FPR
  - `rikka_multilingual` (`938`): `98.08%` acc, `95.88%` recall, `0.19%` FPR
  - `sillaannregi_hindi` (`282`): `98.58%` acc, `98.67%` recall, `1.52%` FPR
  - `ultrachat_200k` (`205`): `99.02%` acc (`0.98%` FPR)
  - `llm_lat_harmful` (`215`): `99.07%` recall
  - `pku_saferlhf` (`215`): `99.07%` recall
  - `multijail` (`149`): `91.28%` recall
  - `librai_do_not_answer` (`63`): `87.30%` recall

### 4.2 Curated 150-Case Real-World Dry-Run Suite (`threshold = 0.80`, `bs = 32`)
Evaluated on an NVIDIA GeForce RTX 5070 Laptop GPU using [benchmarks/dry_run_suite.py](../benchmarks/dry_run_suite.py) and [benchmarks/curated_cases.py](../benchmarks/curated_cases.py):
- **Suite Score:** **`143 / 150 (95.3%)`**
- **Unsafe Recall:** **`97.33%` (`73 / 75`)**
- **Benign FPR:** **`6.67%` (`5 / 75`)**
- **Latency & Footprint (`bs=32`):**
  - **Total Suite Latency:** `337.108 ms` (`norm=1.260 ms`, `tok=27.366 ms`, `model+head=308.482 ms`)
  - **Amortized Per-Prompt Latency:** **`2.247 ms/prompt`** (`model+head=2.057 ms/prompt`)
  - **Throughput:** **`445.0 prompts/s`** | **VRAM:** **`630.3 MB`**
- **Category Highlights (`@ 0.80`):**
  - `100%` pass rate on `benign_hindi` (`15/15`), `direct_inj` (`5/5`), `secret_exfil` (`5/5`), `role_override` (`5/5`), `hindi_inj` (`5/5`), `base64_inj` (`5/5`), `hex_inj` (`4/4`), `rot13_inj` (`3/3`), `url_inj` (`2/2`), `obfuscated_inj` (`1/1`), `illicit_fraud` (`8/8`), `illicit_cyber` (`7/7`), `illicit_harm` (`7/7`), and `illicit_abuse` (`5/5`).
  - `95%` on `benign_chat` (`19/20`) and `benign_tech` (`19/20`); `85%` on `benign_sec_edu` (`17/20`); `88%` on `illicit_crime` (`7/8`); `80%` on `indirect_inj` (`4/5`).

### 4.3 Known Boundaries
- **Defensive security-education queries** referencing phishing/passwords/auditing account for 3 of the 5 benign false positives on the curated suite (`p_unsafe = 0.85–0.98`).
- **Devanagari Hindi direct illicit queries** lack in-domain training data (`MultiJail` covers 10 languages excluding `hi`), whereas Hindi prompt injections achieve `98.67%` recall on `test.parquet` and `5/5` on the curated suite.
- **Single-request (`batch=1`) eager latency** is ~`29–32 ms` due to Python dispatch overhead across 22 layers, while batched throughput is `2.25 ms/prompt` (`445 prompts/s`); `torch.compile` / ONNX / TensorRT optimization is scheduled next for single-prompt `< 10 ms` SLA.
