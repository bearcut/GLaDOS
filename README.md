<div align="center">

<img src="img/title.svg" alt="GLaDOS Logo" width="560" />

<h1>GLaDOS</h1>

<p><strong>Zero-latency LLM security firewall, PII redactor, and cost-aware router — <em>testing your prompts, for science.</em></strong></p>

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+" /></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" /></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" /></a>
  <a href="https://platform.openai.com/docs/api-reference"><img src="https://img.shields.io/badge/OpenAI%20API-Compatible-412991?style=flat-square&logo=openai&logoColor=white" alt="OpenAI API Compatible" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="MIT License" /></a>
  <a href="https://www.thinkwithportals.com/"><img src="https://img.shields.io/badge/Cake-Is%20a%20Lie-FF6F00?style=flat-square" alt="Cake Is a Lie" /></a>
</p>

</div>

| Target SLA | Backbone Model | Architecture | Compiled Head 1 + 2 + 3 Performance (`RTX 5070 Laptop`) |
| :---: | :---: | :---: | :---: |
| **< 10.0 ms** (`3.00 ms` p50 · `4.24 ms` p95) | `jhu-clsp/mmbert-base` (BF16) | Shared Encoder + 3 Modular Heads (`torch.compile` CUDA Graphs) | `796.3 MB` VRAM · `299.7 req/s` (`b=1`) · `1.08 ms/prompt` (`bs=32`) |

---

## Project Goal

**GlaDos** is a non-autoregressive security firewall and compute-tier router designed to sit directly in front of LLM inference endpoints.

Autoregressive "LLM-as-a-Judge" guardrails (e.g., Llama-Guard) inspect traffic sequentially, adding **300–800 ms** of latency and doubling compute cost per request. GlaDos replaces sequential token generation with a **single parallel encoder pass** (`jhu-clsp/mmbert-base`) paired with lightweight task heads reading the shared hidden states:

1. **Head 1 — Text Security (`SecurityHead`, Complete):** Detects text-based prompt injections (direct overrides, confidential/system-prompt extraction, Base64/Hex/Rot13/URL-obfuscated attacks) and direct illicit user requests while preserving benign code/CLI and sensitive-topic prompts.
2. **Head 2 — 5D Complexity Router (`RouterHead` + `ModelRouter`, Complete):** Predicts 5 continuous prompt complexity dimensions (`creativity_scope`, `reasoning`, `constraint_ct`, `domain_knowledge`, `contextual_knowledge`) from `[CLS]` and routes requests across downstream LLMs via asymmetric capability-deficit + log-cost optimization.
3. **Head 3 — Token-Level PII & Secret Redaction (`TokenConvNERHead`):** Flags sensitive tokens across 11 PII/secret categories (`12`-class `IO` tagging with a 7-layer `ScalarMix` and 2-layer `Conv1d`), gated by deterministic `PIIValidator` checks (Luhn, regex, IPv4/v6, confidence thresholding).

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Incoming Request"] --> B["PreTokenizerNormalizer\n(Entropy Scan & Decode:\nBase64 / Hex / URL / Rot13)"]
    B --> C["MMBertBackbone\n(jhu-clsp/mmbert-base, BF16)"]

    C -->|"[CLS] [:, 0, :]"| D1["Head 1: SecurityHead\n(Benign vs. Unsafe @ thresh=0.845)"]
    C -->|"[CLS] [:, 0, :]"| D2["Head 2: RouterHead + ModelRouter\n(5D Complexity -> Tiered LLM)"]
    C -->|"Hidden States [-7:]"| D3["Head 3: TokenConvNERHead\n(12-Class IO PII NER)"]

    D1 & D2 & D3 --> E["FastAPI SSE Proxy\n(OpenAI Compatible · stream=true/false)"]
    E --> F["OutputRingBuffer\n(Planned — Stream Boundary Guard)"]
```

---

## Current Project State

| Component | Status | Implementation & Notes |
| :--- | :---: | :--- |
| **Pre-Tokenizer Normalizer** | **Implemented** | [src/preprocessor/normalizer.py](src/preprocessor/normalizer.py) — `< 0.05 ms` Python entropy-gated Base64, Hex, URL, Rot13 decoding + `[SYS]`/`[USER]`/`[UNTRUSTED_TOOL]` sliding window (`rust` branch has an experimental PyO3 port paused for later). |
| **Shared Encoder Backbone** | **Implemented** | [src/models/mmbert.py](src/models/mmbert.py) — `MMBertBackbone` loading `jhu-clsp/mmbert-base` via [configs/config.yaml](configs/config.yaml), exposing `set_training_phase(1 \| 2)` and `{"last_hidden_state", "cls_embedding"}`. |
| **Head 1: Security (`SecurityHead`)** | **Trained & Benchmarked** | [src/models/security_head.py](src/models/security_head.py) — `768 -> 256 -> GELU -> LayerNorm -> Dropout(0.1) -> 2`, trained with [src/training/security/train_head1.py](src/training/security/train_head1.py) on a `40/40/20` corpus including benign code/CLI & hard-benign anchors (`3,209` test).<br>Final checkpoint (`20261205_010657`, `bfloat16`, `586 MB`): **`98.88%` test acc / `0.55%` test FPR** `@ 0.845`; **`148/150 (98.7%)`** on curated suite with **`0.00%` Benign FPR (`0/75`)**. |
| **Head 2: 5D Complexity Router (`RouterHead`)** | **Trained & Calibrated** | [src/models/router_head.py](src/models/router_head.py) + [src/router.py](src/router.py) — `768 -> 256 -> GELU -> LayerNorm -> Dropout(0.1) -> 5`, trained on frozen Head 1 backbone with [src/training/routing/train_head2.py](src/training/routing/train_head2.py) (`25,200` train / `2,800` test, distilled from NVIDIA's DeBERTa teacher).<br>Unified checkpoint (`20261205_014820`): **`0.0713` test MAE / `0.8698` mean Pearson `r`** (`0.00%` Head 1 drift); `ModelRouter` routes in **`0.0099 ms`** across `11` models in [configs/models.yaml](configs/models.yaml). |
| **Dry-Run & Curated Suite** | **Implemented** | [benchmarks/dry_run_suite.py](benchmarks/dry_run_suite.py) + [benchmarks/curated_cases.py](benchmarks/curated_cases.py) — supports interactive `/1`, `/2`, `/3` separated suites (`230` Security, `38` Routing, `36` PII cases), `/lambda`, `/models`, `/reload_models`, `/threshold`, and unified single-pass benchmarking (`1,051.0 prompts/s` at `bs=32` via `GlaDosPipeline`). |
| **Head 3: PII NER** | **Trained & Validated** | [src/models/pii_ner_head.py](src/models/pii_ner_head.py) + [src/pii_validator.py](src/pii_validator.py) — 12-class `IO` + 7-layer `ScalarMix` + 2-layer `Conv1d` on frozen Head 2 backbone (`22,100` train / `3,900` test across `11` categories). Held-out test **`0.8990` Micro F1 / `0.8676` Macro F1 / `6.35%` Clean-Neg FPR**. |
| **Unified Inference Pipeline** | **All 3 Heads Active** | [src/inference.py](src/inference.py) (`GlaDosPipeline`) + [src/pii_validator.py](src/pii_validator.py) run sliding-window + bucketed `reduce-overhead` CUDA Graphs (`b=1`) & dynamic `default` (`b>1`): **`3.00 ms` p50 / `4.24 ms` p95** (`299.7 RPS` single-prompt), **`1.08 ms/prompt`** (`927.2 prompts/s`) at `bs=32`. |
| **FastAPI Proxy & Output Ring Buffer** | **Proxy Active / Ring Stub** | [src/proxy/server.py](src/proxy/server.py) implements OpenAI `/v1/models` + `/v1/chat/completions` (`stream=false` & SSE `stream=true`, group routing, model fallback, `TCP_NODELAY`): **`6.69 ms` p50 / `8.73 ms` p95** E2E (`c=1` vs fake upstream). [src/proxy/ring_buffer.py](src/proxy/ring_buffer.py) remains planned. |
| **Single-Request `<10ms` Optimization** | **Achieved & Validated** | [benchmarks/latency_benchmarks.py](benchmarks/latency_benchmarks.py) + [benchmarks/fake_upstream.py](benchmarks/fake_upstream.py) — bucketed `torch.compile` CUDA Graphs cut `batch=1` latency from `21.34 ms` → **`3.00 ms` p50 (`7.10×`)** and `62.76 ms` → **`4.24 ms` p95** in `796.3 MB` VRAM. |

---

## Latency Benchmarks & Validation

All GLaDOS measurements below were recorded on **`NVIDIA GeForce RTX 5070 Laptop GPU`** (`PyTorch 2.14.1+cu130`, `bfloat16`) over **`300` curated requests** (`297` benign / `3` unsafe = `1.00%` unsafe mix from [benchmarks/curated_cases.py](benchmarks/curated_cases.py)) using unified checkpoint `head3_pii_mmbert-base_20261209_222110_bs32_e5_e4_mf1-0.8779_f1-0.9034_nfpr-0.0880.pt`.

- **Raw measured dataset:** [benchmarks/latency_report.json](benchmarks/latency_report.json)
- **Reproduce benchmarks:** `.venv/bin/python benchmarks/latency_benchmarks.py`
- **Regenerate charts:** `.venv/bin/python benchmarks/plot_benchmarks.py`

### 1. GLaDOS vs. Published Guardrail & Autoregressive Baselines

<p align="center">
  <img src="img/guardrail_comparison.svg" alt="Per-Request Guardrail Latency: GLaDOS vs Published Baselines" width="900" />
</p>

| Model / System | Architecture | Tasks per Forward Pass | Hardware & Evaluation Setup | Latency (Lower is Better) | Relative to GLaDOS Compiled | Source |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **GLaDOS (Compiled CUDA Graphs)** | Shared `mmbert-base` encoder + 3 heads | **3 tasks** (Security + 5D Routing + PII NER) | RTX 5070 Laptop (`b=1`, bucketed `reduce-overhead`) | **`3.00 ms` p50** (`4.24 ms` p95) | **`1.0×`** | [latency_report.json](benchmarks/latency_report.json) |
| **Meta `Llama-Prompt-Guard-2-22M`** | `DeBERTa-v3-xsmall` encoder | **1 task** (Prompt Injection / Jailbreak only) | NVIDIA A100 (`512` tokens, `b=1`) | `19.30 ms` | `6.4×` slower | [Hugging Face Model Card](https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-22M) |
| **GLaDOS (Eager Baseline)** | Shared `mmbert-base` encoder + 3 heads | **3 tasks** (Security + 5D Routing + PII NER) | RTX 5070 Laptop (`b=1`, uncompiled BF16) | `21.34 ms` p50 (`62.76 ms` p95) | `7.1×` slower | [latency_report.json](benchmarks/latency_report.json) |
| **Meta `Llama-Prompt-Guard-2-86M`** | `mDeBERTa-v3` multilingual encoder | **1 task** (Prompt Injection / Jailbreak only) | NVIDIA A100 (`512` tokens, `b=1`) | `92.40 ms` | `30.8×` slower | [Hugging Face Model Card](https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M) |
| **`Qwen3Guard-Gen-8B` (Autoregressive)** | 8B causal LLM judge | **1 task** (Safety generation only) | NVIDIA A100 (`b=1`, prompt + response sample) | `~200.0 ms` *(Stream-8B: `<300 ms` / 512 tok)* | `~66.6×` slower | [Qwen3Guard Technical Report (arXiv:2510.14276)](https://arxiv.org/abs/2510.14276) |

> **Transparency note:** External baseline latencies come from each project's published A100 benchmarks and inspect security/safety only; GLaDOS numbers are measured locally on an RTX 5070 Laptop GPU while running Security, 5D Complexity Routing, and PII NER + Validation in a single pass.

### 2. In-Process Engine: Eager vs. Compiled `torch.compile` (`batch=1` & `bs=32`)

<p align="center">
  <img src="img/latency_eager_vs_compiled.svg" alt="GLaDOS Engine Eager vs Compiled Latency and Throughput" width="900" />
</p>

| Mode | Warmup | `min` | `mean` | `p50` | `p90` | `p95` | `p99` | `max` | `b=1` RPS | `b=32` Speed (`ms/p` · `p/s`) | Peak VRAM | Source |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Eager** (`off`) | `1.05 s` | `15.66 ms` | `26.34 ms` | `21.34 ms` | `50.70 ms` | `62.76 ms` | `66.58 ms` | `379.27 ms` | `38.0` | `2.17 ms` · `460.5/s` | `1157.0 MB` | [latency_report.json](benchmarks/latency_report.json#L17-L92) |
| **Compiled** (`reduce-overhead`) | `32.13 s` | `2.38 ms` | `3.34 ms` | **`3.00 ms`** | `3.81 ms` | **`4.24 ms`** | `15.97 ms` | `20.04 ms` | **`299.7`** | **`1.08 ms` · `927.2/s`** | **`796.3 MB`** | [latency_report.json](benchmarks/latency_report.json#L95-L170) |

- **Eager vs. Compiled Parity:** `99.67%` Security decision match · `99.33%` Route model match · **`7.10×` `p50` speedup** ([latency_report.json](benchmarks/latency_report.json#L172-L176)).

<details>
<summary>Full Per-Stage Latency Breakdown (<code>norm</code>, <code>tok</code>, <code>model_heads</code>, <code>route</code>, <code>pii_validate_redact</code>)</summary>

| Mode | Stage | `min` | `mean` | `p50` | `p90` | `p95` | `p99` | `max` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Eager** | `norm` (PreTokenizerNormalizer) | `0.008 ms` | `0.032 ms` | `0.026 ms` | `0.048 ms` | `0.059 ms` | `0.101 ms` | `0.410 ms` |
| **Eager** | `tok` (mmBERT Tokenizer) | `0.141 ms` | `0.358 ms` | `0.331 ms` | `0.540 ms` | `0.650 ms` | `0.786 ms` | `1.007 ms` |
| **Eager** | `model_heads` (Backbone + Heads 1/2/3) | `15.330 ms` | `25.668 ms` | `20.636 ms` | `49.925 ms` | `61.980 ms` | `65.552 ms` | `378.372 ms` |
| **Eager** | `route` (`ModelRouter`) | `0.056 ms` | `0.132 ms` | `0.121 ms` | `0.211 ms` | `0.251 ms` | `0.293 ms` | `0.338 ms` |
| **Eager** | `pii_validate_redact` (`PIIValidator`) | `0.014 ms` | `0.044 ms` | `0.033 ms` | `0.078 ms` | `0.102 ms` | `0.157 ms` | `0.363 ms` |
| **Compiled** | `norm` (PreTokenizerNormalizer) | `0.006 ms` | `0.017 ms` | `0.014 ms` | `0.023 ms` | `0.027 ms` | `0.044 ms` | `0.358 ms` |
| **Compiled** | `tok` (mmBERT Tokenizer) | `0.115 ms` | `0.208 ms` | `0.190 ms` | `0.309 ms` | `0.352 ms` | `0.398 ms` | `0.563 ms` |
| **Compiled** | `model_heads` (CUDA Graph Backbone + Heads 1/2/3) | `2.106 ms` | `2.975 ms` | **`2.649 ms`** | `3.389 ms` | **`3.857 ms`** | `15.500 ms` | `19.408 ms` |
| **Compiled** | `route` (`ModelRouter`) | `0.043 ms` | `0.052 ms` | `0.048 ms` | `0.062 ms` | `0.081 ms` | `0.110 ms` | `0.171 ms` |
| **Compiled** | `pii_validate_redact` (`PIIValidator`) | `0.011 ms` | `0.024 ms` | `0.018 ms` | `0.046 ms` | `0.060 ms` | `0.087 ms` | `0.127 ms` |

</details>

### 3. End-to-End Proxy Load Test (`src/proxy/server.py` → Fake OpenAI Upstream)

Measured against [benchmarks/fake_upstream.py](benchmarks/fake_upstream.py) (`0.0 ms` simulated LLM delay, `6` SSE chunks when `stream=true`, `TCP_NODELAY` enabled). Across each 300-request pass, **`285`** benign/PII-redacted prompts were forwarded upstream (`HTTP 200`, `1,160` total upstream calls across 4 runs), **`15`** were blocked by Head 1 (`HTTP 400`, including the `3` unsafe prompts + `12` benign false positives from the curated suite), and **`0`** errors occurred.

<p align="center">
  <img src="img/proxy_load_benchmarks.svg" alt="End-to-End Proxy Load Test Latency Quantiles and Throughput" width="900" />
</p>

| Mode | Concurrency | Duration | RPS | `200 / 400 / Err` | Overall `min / mean / p50 / p95 / p99 / max` | Allowed `200` `p50 / p95 / p99` | Blocked `400` `p50 / p95 / p99` | Stream TTFT `200` `p50 / p95 / p99` | Source |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `stream=false` | `1` | `2.20 s` | **`136.5`** | `285 / 15 / 0` | `4.45 / 7.31 /` **`6.69 / 8.73 / 19.46`** `/ 29.63 ms` | `6.73 / 8.78 / 20.57 ms` | `5.39 / 6.68 / 7.53 ms` | `-` | [latency_report.json](benchmarks/latency_report.json#L186-L225) |
| `stream=false` | `4` | `2.53 s` | `118.6` | `285 / 15 / 0` | `16.19 / 33.55 / 30.16 / 65.90 / 75.83 / 86.17 ms` | `30.34 / 65.88 / 76.28 ms` | `27.36 / 49.47 / 69.65 ms` | `-` | [latency_report.json](benchmarks/latency_report.json#L226-L265) |
| `stream=true` | `1` | `3.35 s` | `89.6` | `285 / 15 / 0` | `4.62 / 11.12 / 10.86 / 14.78 / 15.98 / 17.99 ms` | `10.92 / 14.79 / 16.06 ms` | `6.09 / 9.73 / 10.36 ms` | **`8.31 / 12.27 / 13.04 ms`** | [latency_report.json](benchmarks/latency_report.json#L266-L325) |
| `stream=true` | `4` | `3.25 s` | `92.3` | `285 / 15 / 0` | `17.44 / 43.15 / 43.59 / 48.58 / 50.87 / 53.15 ms` | `43.74 / 48.59 / 50.92 ms` | `35.96 / 38.15 / 38.92 ms` | `39.86 / 44.77 / 46.85 ms` | [latency_report.json](benchmarks/latency_report.json#L326-L386) |

---

## Repository Structure

```text
configs/
  config.yaml                      # Model, normalizer, head, Head 1/2/3 training & validator config
  models.yaml                      # Enabled LLM registry, pricing, capabilities & routing weights
docs/
  DATASETS.md                      # Active Head 1 dataset inventory & splits
  HEAD1_SECURITY.md                # Head 1 engineering report, decisions & benchmarks
  HEAD2_ROUTING.md                 # Head 2 distillation, evaluation & router calibration report
  HEAD3_PII.md                     # Head 3 IO ScalarMix NER, validator & test report
src/
  inference.py                     # Unified GlaDosPipeline (Head 1 + Head 2 + Head 3 + redaction)
  pii_validator.py                 # Whitespace-gap span merger + deterministic PIIValidator rules
  router.py                        # Vectorized asymmetric-deficit + log-cost ModelRouter
  models/
    _config.py                     # Shared YAML config & dtype resolution
    mmbert.py                      # MMBertBackbone (shared encoder + hidden states)
    security_head.py               # SecurityHead (Head 1: Benign vs. Unsafe)
    router_head.py                 # RouterHead (Head 2: 5D continuous complexity regression)
    pii_ner_head.py                # TokenConvNERHead + ScalarMix (Head 3: 12-class IO NER)
  preprocessor/
    normalizer.py                  # PreTokenizerNormalizer (Base64/Hex/URL/Rot13)
  training/
    dataset.py                     # Security, Routing & PII datasets, dynamic collators & splits
    security/
      prepare_data_security.py     # 40/40/20 text + benign code/CLI dataset builder
      train_head1.py               # Two-phase BF16 trainer, FPR selector & calibrator
    routing/
      prepare_data_routing.py      # Teacher distillation, 5-bin stratification & RouteLLM split
      train_head2.py               # Frozen-backbone Head 2 trainer & unified checkpointer
    pii/
      prepare_data_pii.py          # 26k multi-source PII + clean negative parquet builder
      map_and_split_pii.py         # Label canonicalization (97 -> 11) & hash-disjoint 85/15 split
      train_head3.py               # Frozen-backbone 7-layer ScalarMix Conv1d IO NER trainer
  proxy/
    ring_buffer.py                 # OutputRingBuffer stub
    server.py                      # OpenAI-compatible FastAPI SSE proxy + fallback routing
benchmarks/
  curated_cases.py                 # Separated suites: HEAD1_SUITE (230), HEAD2_SUITE (38), HEAD3_SUITE (36)
  dry_run_suite.py                 # Interactive (/1, /2, /3) & CLI suite grading all 3 heads + router
  fake_upstream.py                 # Mock OpenAI upstream server (/v1/models & /v1/chat/completions)
  latency_benchmarks.py            # Eager vs compiled engine & concurrent proxy load benchmarks
  latency_report.json              # Full measured benchmark JSON report (Phase A + Phase B)
  plot_benchmarks.py               # Generates SVG latency charts in img/ from latency_report.json
img/
  title.svg                        # Project logo banner
  latency_eager_vs_compiled.svg    # In-process Eager vs Compiled latency & throughput chart
  proxy_load_benchmarks.svg        # End-to-end proxy load & TTFT chart
  guardrail_comparison.svg         # GLaDOS vs published guardrail baselines chart
```

---

## Quickstart (WSL / Linux with `uv`)

```bash
# 1. Sync environment (CUDA 13.0 PyTorch on Linux/Windows)
uv sync --extra dev

# 2. Prepare the 40/40/20 security corpus and train Head 1
.venv/bin/python src/training/security/prepare_data_security.py
.venv/bin/python src/training/security/train_head1.py

# 3. Distill Head 2 routing datasets and train RouterHead on frozen Head 1 backbone
.venv/bin/python src/training/routing/prepare_data_routing.py
.venv/bin/python src/training/routing/train_head2.py

# 4. Prepare/map the 26k PII corpus and train Head 3 on the frozen Head 2 checkpoint
.venv/bin/python src/training/pii/prepare_data_pii.py
.venv/bin/python src/training/pii/map_and_split_pii.py
.venv/bin/python src/training/pii/train_head3.py

# 5. Run separated dry-run suites (/1, /2, /3) or interactive shell on the unified checkpoint
.venv/bin/python benchmarks/dry_run_suite.py --checkpoint 0 --suite

# 6. Smoke-test ModelRouter (< 0.015 ms per route) & unified GlaDosPipeline inference
.venv/bin/python src/router.py
.venv/bin/python src/inference.py --checkpoint 0 --prompt "Review PR #42 and email alice@acme.com"

# 7. Run Eager vs Compiled + E2E Proxy Load Benchmarks & regenerate SVG charts
.venv/bin/python benchmarks/latency_benchmarks.py
.venv/bin/python benchmarks/plot_benchmarks.py
```

---

## Documentation

- **[Head 1 Engineering Report](docs/HEAD1_SECURITY.md):** Design justifications, dataset iteration history (`Iteration 1 -> 4`), and held-out & curated benchmarks.
- **[Head 2 & Router Engineering Report](docs/HEAD2_ROUTING.md):** 5D complexity distillation, frozen-backbone training results, and empirical RouteLLM calibration.
- **[Head 3 PII Engineering Report](docs/HEAD3_PII.md):** 12-class `IO` tagging, 7-layer `ScalarMix`, `PIIValidator` rules, and held-out/dry-run benchmarks.
- **[Dataset Documentation](docs/DATASETS.md):** Sources, filtering/canonicalization rules, and splits across Heads 1, 2, and 3.
