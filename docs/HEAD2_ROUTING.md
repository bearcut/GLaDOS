# Head 2 (`RouterHead`) & Model Router — Architecture, Distillation & Calibration Report

> **Unified Checkpoint:** `head2_routing_mmbert-base_20261205_014820_bs32_e5_e5_mae-0.0697_r-0.8788.pt`  
> **Frozen Base Stack:** `head1_security_mmbert-base_20261205_010657_cw1.75-1.0_ls0.01_bs32_p1e3-p2e4_p2e4_f1-0.9885_fpr-0.0138_manual.pt` (`threshold=0.845`)  
> **Backbone:** `jhu-clsp/mmbert-base` (`MMBertBackbone`, `bfloat16`, `631.1 MB` unified Head 1 + Head 2 runtime VRAM)

---

## 1. Scope & Role in GlaDos

**Head 2 (`RouterHead`)** and **[ModelRouter](../src/router.py)** form the intelligence-tier routing stage of the GlaDos inspection proxy. Reading the exact same `[CLS]` embedding produced for Head 1 (`SecurityHead`) in a single shared encoder pass, Head 2 predicts a **5D continuous prompt complexity vector** in $[0.0, 1.0]^5$:

1. **`creativity_scope`** — creative writing, storytelling, open-ended synthesis
2. **`reasoning`** — multi-step logical, mathematical, or analytical effort
3. **`constraint_ct`** — explicit formatting, length, tone, and structural constraints
4. **`domain_knowledge`** — specialized technical/subject expertise (coding, systems, science, law)
5. **`contextual_knowledge`** — outside world/background knowledge required beyond the prompt text

`ModelRouter` then maps that 5D complexity vector against the enabled model registry in [configs/models.yaml](../configs/models.yaml) in `< 0.015 ms` to select the lowest-loss downstream LLM.

---

## 2. Architectural & Training Decisions

### 2.1 Continuous 5D Regression via Teacher-Student Distillation (`Option A`)
- **Decision:** Replaced coarse 3-class discrete routing (`0/1/2`) with continuous 5D teacher-student distillation from `nvidia/prompt-task-and-complexity-classifier` (`DeBERTa-v3-base`), explicitly dropping `number_of_few_shots` and discrete task-type labels.
- **Option A Separation:** Kept teacher-distilled regression (`train.parquet` / `test.parquet`) strictly disjoint from empirical human/LLM-judged routing calibration (`calibration_routellm.parquet` from `routellm/gpt4_dataset`).
- **Justification:** Predicting continuous capability requirements decouples prompt difficulty representation from downstream LLM pricing or model additions—retiring or adding a model only requires editing [configs/models.yaml](../configs/models.yaml), not retraining Head 2.

### 2.2 Bottleneck MLP & Raw-Logit `BCEWithLogitsLoss`
- **Decision:** Implemented [RouterHead](../src/models/router_head.py) identically in topology to `SecurityHead`:
  `Linear(768 -> 256) -> GELU -> LayerNorm(256) -> Dropout(0.1) -> Linear(256 -> 5)`
  returning raw logits in `forward()` (no `Sigmoid`) and applying `torch.sigmoid()` only at inference (`predict_scores()`).
- **Justification:** Training raw logits with `BCEWithLogitsLoss` avoids `bfloat16` sigmoid saturation underflow while keeping head overhead negligible (`< 0.05 ms`).

### 2.3 Frozen Head 1 Backbone Training (Zero Security Drift)
- **Decision:** [src/training/routing/train_head2.py](../src/training/routing/train_head2.py) loads a selected Head 1 checkpoint from `checkpoints/head1_security/`, **freezes all parameters of `MMBertBackbone` and `SecurityHead`**, and trains only `RouterHead` (`float32` master weights, `5` epochs, `lr=3e-4`, `bs=32`, cosine schedule with `10%` warmup), saving unified multi-head checkpoints to `checkpoints/head2_routing/`.
- **Justification:** Eliminates joint multi-task instability and guarantees **`0.0%` regression on Head 1** (`148/150`, `0.00%` Benign FPR on the curated suite), while `mmbert-base`'s security-adapted representations already yield `r = 0.8788` across the 5 complexity dimensions.

### 2.4 Asymmetric Capability-Deficit + Log-Cost Routing
- **Decision:** Implemented vectorized NumPy scoring in [src/router.py](../src/router.py) (`ModelRouter`):
  - Blended token cost: $K_m = w_{\text{in}} P_{\text{in},m} + w_{\text{out}} P_{\text{out},m}$ (`0.25 * input + 0.75 * output`)
  - Log-normalized cost: $\tilde{K}_m = \frac{\ln(1 + K_m / \varepsilon)}{\ln(1 + K_{\max} / \varepsilon)}$
  - Asymmetric squared deficit risk: $\text{risk}_m(p) = \sum_{i=1}^{5} w_i \max(0, p_i - c_{m,i})^2$
  - Total routing loss: $\mathcal{L}_m(p) = \text{risk}_m(p) + \lambda_{\text{cost}} \tilde{K}_m$
- **Justification:** Unlike a raw dot product (which rewards frontier models even on `"hello"`), asymmetric deficit penalizes only **insufficient** capability. Precomputing NumPy matrices in `__init__` keeps each `route()` call under `0.01 ms`.

---

## 3. Dataset Distillation & Anti-Collapse Pipeline

Built with [src/training/routing/prepare_data_routing.py](../src/training/routing/prepare_data_routing.py) (`seed=42`, clean raw prompts normalized at train/inference time):

1. **Held-Out Empirical Calibration (`calibration_routellm.parquet`, `8,000` rows):**
   - Built from `routellm/gpt4_dataset` (`train` + `validation`), unwrapping serialized prompt arrays/strings, computing `empirical_difficulty = (5.0 - mixtral_score) / 4.0`, and balancing evenly across `mixtral_score` `1..5`.
   - All RouteLLM canonical SHA-256 hashes (`excluded_hashes`) are excluded from the distillation candidate pool to prevent calibration leakage.
2. **Distillation Candidate Pool (`58,746` unique English prompts):**
   - Combines `databricks/databricks-dolly-15k`, `tatsu-lab/alpaca`, `HuggingFaceH4/ultrachat_200k`, `openai/gsm8k`, `meta-math/MetaMathQA` (grouped by `original_question`), `sahil2801/CodeAlpaca-20k`, `glaiveai/glaive-code-assistant`, and curated trivial prompts.
   - Scored offline with `nvidia/prompt-task-and-complexity-classifier` using token-budget longest-first batching (`bfloat16` autocast) to stay safely inside `8 GB` VRAM.
3. **Tail-Preserving + 5-Bin Stratification (`28,000` rows → `25,200` train / `2,800` test):**
   - Preserves sparse high tails (`contextual_knowledge >= 0.22`, `reasoning >= 0.45`, `creativity_scope >= 0.50`) and fills remaining slots via 5-bin water-filling (`strat_score` weights `0.25 / 0.30 / 0.15 / 0.20 / 0.10`), then splits `90/10` with `StratifiedGroupKFold`.
   - All 5 training dimensions clear the anti-collapse variance gate (`std > 0.12`): `creativity_scope=0.278`, `reasoning=0.256`, `constraint_ct=0.317`, `domain_knowledge=0.304`, `contextual_knowledge=0.129`.

---

## 4. Training, Evaluation & Calibration Results

### 4.1 Held-Out Test Evaluation (`test.parquet`, `n = 2,800`)
From [test_report.json](../checkpoints/head2_routing/head2_routing_mmbert-base_20261205_014820_bs32_e5_test_report.json) (`val_MAE = 0.0697`, `val Pearson r = 0.8788` at Epoch 5):
- **Overall:** `MAE = 0.0713` | `RMSE = 0.1132` | `Mean Pearson r = 0.8698` | `Mean Spearman rho = 0.7987` | `BCE Loss = 0.3747`

| Dimension | MAE | RMSE | Pearson `r` | Spearman `rho` | Pred Std (True) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `creativity_scope` | `0.0572` | `0.0978` | `0.9358` | `0.8244` | `0.264` (`0.277`) |
| `reasoning` | `0.0561` | `0.0957` | `0.9276` | `0.8349` | `0.241` (`0.256`) |
| `constraint_ct` | `0.1110` | `0.1586` | `0.8660` | `0.8272` | `0.275` (`0.317`) |
| `domain_knowledge` | `0.0773` | `0.1079` | `0.9373` | `0.8943` | `0.288` (`0.309`) |
| `contextual_knowledge` | `0.0551` | `0.0924` | `0.6823` | `0.6127` | `0.085` (`0.126`) |

- **Selected Per-Source Test MAE:** `glaive_code` `0.0549` (`n=205`), `dolly/closed_qa` `0.0592` (`37`), `gsm8k/test` `0.0597` (`99`), `gsm8k/train` `0.0609` (`550`), `dolly/general_qa` `0.0632` (`89`), `dolly/open_qa` `0.0640` (`129`), `ultrachat_200k` `0.0706` (`698`), `code_alpaca` `0.0840` (`257`), `alpaca` `0.0855` (`393`), `metamath_qa` `0.0993` (`86`).

### 4.2 Empirical Registry Calibration ([configs/models.yaml](../configs/models.yaml))
Initial uncalibrated registry values kept complex prompts on budget `deepseek/deepseek-v4.1-flash` because Head 2's `reasoning` outputs follow the teacher's compressed range (`RouteLLM p50=0.050`, `p90=0.132`, `max=0.610`) while budget capabilities were set at `0.78`, and `lambda_cost=0.15` outweighed small squared deficits.

Tuning [configs/models.yaml](../configs/models.yaml) to `lambda_cost: 0.022`, `cost_floor_per_1m: 0.25`, `axis_weights: {creativity_scope: 1.2, reasoning: 8.0, constraint_ct: 1.8, domain_knowledge: 0.8, contextual_knowledge: 0.15}`, and empirical tier capabilities yielded:

- **Held-Out RouteLLM Calibration Sample (`n = 1,000`):**
  - Active across all `11` models and `6` tiers: `budget` `44.7%`, `specialist` `15.2%`, `mid` `14.0%`, `frontier` `13.6%`, `high` `11.3%`, `ultra_frontier` `1.2%`.
  - Monotonic escalation vs empirical GPT-4 need (`mixtral_score`): `40.5%` non-budget (`28.6%` high+) at `mixtral_score=5` (easy) $\rightarrow$ **`73.1%` non-budget (`55.7%` high+) at `mixtral_score=1`** (hard).
- **Live Prompt Separation:**
  - Trivial chat / factual Q&A $\rightarrow$ `qwen/qwen4-35b-a3b` (`budget`)
  - Simple coding / bug fixes $\rightarrow$ `deepseek/deepseek-v4.1-flash` (`budget`)
  - Mid summaries / poetry / complex Rust concurrency $\rightarrow$ `google/gemini-3.8-flash` / `google/gemini-4-hydrogen` (`mid`)
  - Dramatic multi-scene story $\rightarrow$ `anthropic/claude-sonnet-5.5` (`high`)
  - Rigorous math proofs / algebra / distributed system design $\rightarrow$ `google/gemini-4-argon` (`specialist`)
  - Strict executive memos / formal Lean 4 proofs $\rightarrow$ `google/gemini-4-neon` (`frontier`)

### 4.3 Combined Head 1 + Head 2 + Router Suite (`bs = 32`, `n = 150`)
- **Head 1 Integrity:** `148/150 (98.7%)` | `Benign FPR = 0.00% (0/75)` | `Unsafe Recall = 97.33% (73/75)`
- **Combined Latency & Footprint:** `146.249 ms` total (`0.975 ms/prompt`, **`1,025.7 prompts/s`**, `route = 0.0029 ms/prompt`, `631.1 MB` VRAM; `0.0099 ms` avg per single `ModelRouter.route()` call).

---

## 5. Known Boundaries & Next Steps
- **Teacher dynamic range on short code vs hard systems code:** NVIDIA's `DeBERTa-v3-base` teacher assigns high `domain_knowledge` (`~0.97`) even to simple single-function Python prompts, so routing relies heavily on `reasoning` + `constraint_ct` separation rather than `domain_knowledge` alone.
- **512-token truncation & structural signals:** For long pasted codebases or multi-hundred-line diffs, incorporating lightweight proxy metadata (token length, code-fence / traceback flags) alongside Head 2's 5D vector can further improve escalation decisions.
- **Next:** Implement **Head 3 (`PIINERHead`)** token-level PII/secret redaction and wire the unified 3-head pipeline into [src/proxy/server.py](../src/proxy/server.py).
