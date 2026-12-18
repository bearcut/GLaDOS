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

<p>
  <a href="#features">Features</a> &nbsp;·&nbsp;
  <a href="#demo">Demo</a> &nbsp;·&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#quickstart">Quickstart</a>
</p>

</div>

| Target SLA | Backbone Model | Architecture | Compiled Head 1 + 2 + 3 Performance (`RTX 5070 Laptop`) |
| :---: | :---: | :---: | :---: |
| **< 10.0 ms** (`3.00 ms` p50 · `4.24 ms` p95) | `jhu-clsp/mmbert-base` (BF16) | Shared Encoder + 3 Modular Heads (`torch.compile` CUDA Graphs) | `796.3 MB` VRAM · `299.7 req/s` (`b=1`) · `1.08 ms/prompt` (`bs=32`) |

---

## What Is GLaDOS?

**GLaDOS** is a non-autoregressive, **natively multilingual** AI security firewall, PII redactor, and cost-aware LLM router designed to sit directly in front of OpenAI-compatible inference endpoints (`3.00 ms` p50, `796.3 MB` VRAM).

Powered by a single shared **`jhu-clsp/mmbert-base`** encoder pass (`torch.compile` CUDA Graphs) rather than sequential token generation, GLaDOS executes all three gateway checks simultaneously and supports multiple languages natively (including explicit training on **Devanagari Hindi** and Indian/multilingual datasets):

1. **Head 1 — Prompt Security (`SecurityHead`):** Flags direct/indirect prompt injections, confidential extraction attempts, and Base64/Hex/Rot13/URL-encoded attacks alongside direct illicit requests across English and multilingual/Hindi inputs.
2. **Head 2 — 5D Complexity Router (`RouterHead` + `ModelRouter`):** Predicts a 5D continuous complexity profile (`creativity_scope`, `reasoning`, `constraint_ct`, `domain_knowledge`, `contextual_knowledge`) from `[CLS]` and selects the lowest-loss downstream LLM via squared capability-deficit + log-cost optimization.
3. **Head 3 — Token-Level PII & Secret Redaction (`TokenConvNERHead`):** Locates 11 sensitive entity classes (`12`-class `IO` tagging with a 7-layer `ScalarMix` + 2-layer `Conv1d`), verified by deterministic `PIIValidator` rules (Luhn card checksums, IPv4/IPv6, phone bounds, email syntax, optional PAN/Aadhaar Verhoeff) before prompts leave the proxy.

---

## The Problem We Are Solving

Modern LLM gateways typically choose between **high-latency guardrails**, **English-only classifiers**, or **blind pass-through proxies**:

- **Autoregressive Judge Overhead:** Running causal "LLM-as-a-Judge" guardrails sequentially adds heavy latency (`~200 ms+` even for a single safety check on datacenter GPUs like A100) — and requires separate inference calls if you also need prompt complexity routing and structured PII redaction.
- **Multilingual Blind Spots & Obfuscation:** Most open-source classifiers rely on English-only encoders, breaking on non-Latin prompts (such as Devanagari Hindi), multilingual inputs, and simple Base64/Hex/Rot13 encoding tricks.
- **Wasted Frontier Spend & Secret Leakage:** Forwarding every prompt directly to an expensive frontier model burns budget on trivial queries while exposing raw API keys, payment cards, and government IDs upstream.

**GLaDOS** solves all three in **one parallel forward pass** under `10 ms` on a single 8 GB consumer GPU.

---

## How It Works (Single-Pass Architecture)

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

## Module Status & Implementation Breakdown

| Component | Status | Implementation & Notes |
| :--- | :---: | :--- |
| **Pre-Tokenizer Normalizer** | **Implemented** | [src/preprocessor/normalizer.py](src/preprocessor/normalizer.py) — `< 0.05 ms` Python entropy-gated Base64, Hex, URL, Rot13 decoding + `[SYS]`/`[USER]`/`[UNTRUSTED_TOOL]` sliding window (`rust` branch has an experimental PyO3 port paused for later). |
| **Shared Encoder Backbone** | **Implemented** | [src/models/mmbert.py](src/models/mmbert.py) — `MMBertBackbone` loading `jhu-clsp/mmbert-base` via [configs/config.yaml](configs/config.yaml), exposing `set_training_phase(1 \| 2)` and `{"last_hidden_state", "cls_embedding"}`. |
| **Head 1: Security (`SecurityHead`)** | **Trained & Benchmarked** | [src/models/security_head.py](src/models/security_head.py) — `768 -> 256 -> GELU -> LayerNorm -> Dropout(0.1) -> 2`, trained with [src/training/security/train_head1.py](src/training/security/train_head1.py) on a `40/40/20` corpus (`3,209` test, `bfloat16`, `586 MB`): **`98.88%` test acc / `0.55%` test FPR** `@ 0.845`; **`148/150 (98.7%)`** on curated suite with **`0.00%` Benign FPR (`0/75`)**. |
| **Head 2: 5D Complexity Router (`RouterHead`)** | **Trained & Calibrated** | [src/models/router_head.py](src/models/router_head.py) + [src/router.py](src/router.py) — `768 -> 256 -> GELU -> LayerNorm -> Dropout(0.1) -> 5`, trained on frozen Head 1 backbone with [src/training/routing/train_head2.py](src/training/routing/train_head2.py) (`25,200` train / `2,800` test, distilled from NVIDIA's DeBERTa teacher): **`0.0713` test MAE / `0.8698` mean Pearson `r`** (`0.00%` Head 1 drift); `ModelRouter` routes in **`0.0099 ms`** across `11` models in [configs/models.yaml](configs/models.yaml). |
| **Dry-Run & Curated Suite** | **Implemented** | [benchmarks/dry_run_suite.py](benchmarks/dry_run_suite.py) + [benchmarks/curated_cases.py](benchmarks/curated_cases.py) — supports interactive `/1`, `/2`, `/3` separated suites (`230` Security, `38` Routing, `36` PII cases), `/lambda`, `/models`, `/reload_models`, `/threshold`, and unified single-pass benchmarking (`1,051.0 prompts/s` at `bs=32` via `GlaDosPipeline`). |
| **Head 3: PII NER** | **Trained & Validated** | [src/models/pii_ner_head.py](src/models/pii_ner_head.py) + [src/pii_validator.py](src/pii_validator.py) — 12-class `IO` + 7-layer `ScalarMix` + 2-layer `Conv1d` on frozen Head 2 backbone (`22,100` train / `3,900` test across `11` categories). Held-out test **`0.8990` Micro F1 / `0.8676` Macro F1 / `6.35%` Clean-Neg FPR**. |
| **Unified Inference Pipeline** | **All 3 Heads Active** | [src/inference.py](src/inference.py) (`GlaDosPipeline`) + [src/pii_validator.py](src/pii_validator.py) run sliding-window + bucketed `reduce-overhead` CUDA Graphs (`b=1`) & dynamic `default` (`b>1`): **`3.00 ms` p50 / `4.24 ms` p95** (`299.7 RPS` single-prompt), **`1.08 ms/prompt`** (`927.2 prompts/s`) at `bs=32`. |
| **FastAPI Proxy & Output Ring Buffer** | **Proxy Active / Ring Stub** | [src/proxy/server.py](src/proxy/server.py) implements OpenAI `/v1/models` + `/v1/chat/completions` (`stream=false` & SSE `stream=true`, group routing, model fallback, `TCP_NODELAY`): **`6.69 ms` p50 / `8.73 ms` p95** E2E (`c=1` vs fake upstream). [src/proxy/ring_buffer.py](src/proxy/ring_buffer.py) remains planned. |
| **Single-Request `<10ms` Optimization** | **Achieved & Validated** | [benchmarks/latency_benchmarks.py](benchmarks/latency_benchmarks.py) + [benchmarks/fake_upstream.py](benchmarks/fake_upstream.py) — bucketed `torch.compile` CUDA Graphs cut `batch=1` latency from `21.34 ms` → **`3.00 ms` p50 (`7.10×`)** and `62.76 ms` → **`4.24 ms` p95** in `796.3 MB` VRAM. |

---

## Features

- **Single-Pass Multi-Head Inspection (`3.00 ms` p50):** Shares one frozen `jhu-clsp/mmbert-base` forward pass (`796.3 MB` VRAM, `torch.compile` CUDA Graphs) across prompt security (`SecurityHead`), 5D complexity routing (`RouterHead` + `ModelRouter`), and token-level PII/secret redaction (`TokenConvNERHead`).
- **Multilingual & Explicitly Trained on Hindi Corpora:** Built on multilingual `mmbert-base` and explicitly trained on Hindi & Indic datasets — including **Devanagari Hindi** security/injection splits (`sillaannregi_hindi`, `98.58%` test accuracy), `MultiJail` (`10` languages), `rikka_multilingual`, **`maskara_indian_pii`** (`8,000` Indian PAN/Aadhaar/Hinglish rows), and `ai4privacy_openpii` (`4,000` multilingual rows).
- **Pre-Tokenizer Normalizer & Sliding Window:** Entropy-gated Base64, Hex, URL, and Rot13 decoding (`< 0.05 ms`) paired with configurable overlapping sliding-window scanning (`max_context: 512`, `stride: 384`, `overlap: 128`) to catch long-context tail payloads.
- **Deterministic PII Validation:** Post-processes neural NER spans via Luhn card checksums, IPv4/IPv6 validation, phone digit bounds, email syntax checks, optional strict Indian PAN / 12-digit Aadhaar Verhoeff checksums, and per-entity confidence thresholds (`PIIValidator`).
- **Cost-Aware Tiered LLM Routing:** Computes squared capability-deficit risk plus log-normalized pricing in `< 0.015 ms` (`ModelRouter`) across grouped providers in [configs/models.yaml](configs/models.yaml) with automatic fallback on `429` / `5xx`.
- **OpenAI-Compatible Streaming Proxy:** Drop-in FastAPI `/v1/models` and `/v1/chat/completions` gateway (`stream=false` and `stream=true` SSE) exposing `X-GLaDOS-Model` and `X-GLaDOS-Tier` routing headers.

---

## Demo

> Demo screenshots / GIFs coming soon — drop assets into `img/` and embed them below.

<!--
<p align="center">
  <img src="img/demo_proxy.png" alt="GLaDOS Proxy Routing & Redaction Demo" width="840" />
</p>
-->

---

## Benchmarks

All GLaDOS measurements were recorded on **NVIDIA GeForce RTX 5070 Laptop GPU** (`PyTorch 2.14.1+cu130`, `bfloat16`) over **300 curated prompts** (297 benign / 3 unsafe, 1.00% unsafe mix from [benchmarks/curated_cases.py](benchmarks/curated_cases.py)).

- **Raw benchmark dataset:** [benchmarks/latency_report.json](benchmarks/latency_report.json)
- **Run command:** `python benchmarks/latency_benchmarks.py`

### 1. GLaDOS vs. Published Guardrails

<p align="center">
  <img src="img/guardrail_comparison.svg" alt="Per-Request Guardrail Latency: GLaDOS vs Published Baselines" width="900" />
</p>

| Model | Tasks per Pass | Setup | Latency | Source |
| :--- | :--- | :--- | :---: | :--- |
| **GLaDOS (Compiled CUDA Graphs)** | Security + 5D Routing + PII NER | RTX 5070 Laptop (b=1) | **3.00 ms** p50 | [latency_report.json](benchmarks/latency_report.json) |
| Llama-Prompt-Guard-2-22M | Security only | NVIDIA A100 (512 tok, b=1) | 19.30 ms | [Hugging Face](https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-22M) |
| **GLaDOS (Eager Baseline)** | Security + 5D Routing + PII NER | RTX 5070 Laptop (b=1) | 21.34 ms p50 | [latency_report.json](benchmarks/latency_report.json) |
| Llama-Prompt-Guard-2-86M | Security only | NVIDIA A100 (512 tok, b=1) | 92.40 ms | [Hugging Face](https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M) |
| Qwen3Guard-Gen-8B *(Autoreg.)* | Safety only | NVIDIA A100 (b=1) | ~200.0 ms | [arXiv:2510.14276](https://arxiv.org/abs/2510.14276) |

> External latencies reflect published A100 security-only benchmarks; GLaDOS numbers are measured on RTX 5070 Laptop GPU running all three heads in a single pass.

### 2. In-Process Engine: Eager vs. Compiled (`torch.compile`)

<p align="center">
  <img src="img/latency_eager_vs_compiled.svg" alt="GLaDOS Engine Eager vs Compiled Latency and Throughput" width="900" />
</p>

| Mode | p50 / p95 / p99 (b=1) | b=1 RPS | b=32 Throughput | Warmup | Peak VRAM | Source |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Eager (`off`) | 21.34 / 62.76 / 66.58 ms | 38.0 | 2.17 ms/p (460.5/s) | 1.05 s | 1157.0 MB | [Eager JSON](benchmarks/latency_report.json#L17-L92) |
| **Compiled** (`reduce-overhead`) | **3.00 / 4.24 / 15.97 ms** | **299.7** | **1.08 ms/p** (927.2/s) | 32.13 s | **796.3 MB** | [Compiled JSON](benchmarks/latency_report.json#L95-L170) |

- **Speedup & Parity:** **7.10×** `p50` speedup · 99.67% security match · 99.33% route match ([Parity JSON](benchmarks/latency_report.json#L172-L176)).

<details>
<summary>Full Engine Quantiles &amp; Stage Breakdown (all values in ms)</summary>

| Mode &amp; Stage | min | mean | p50 | p90 | p95 | p99 | max |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Eager — Total (wall)** | 15.66 | 26.34 | 21.34 | 50.70 | 62.76 | 66.58 | 379.27 |
| Eager — `norm` | 0.008 | 0.032 | 0.026 | 0.048 | 0.059 | 0.101 | 0.410 |
| Eager — `tok` | 0.141 | 0.358 | 0.331 | 0.540 | 0.650 | 0.786 | 1.007 |
| Eager — `model_heads` | 15.33 | 25.67 | 20.64 | 49.93 | 61.98 | 65.55 | 378.37 |
| Eager — `route` | 0.056 | 0.132 | 0.121 | 0.211 | 0.251 | 0.293 | 0.338 |
| Eager — `pii_validate_redact` | 0.014 | 0.044 | 0.033 | 0.078 | 0.102 | 0.157 | 0.363 |
| **Compiled — Total (wall)** | 2.38 | 3.34 | **3.00** | 3.81 | **4.24** | 15.97 | 20.04 |
| Compiled — `norm` | 0.006 | 0.017 | 0.014 | 0.023 | 0.027 | 0.044 | 0.358 |
| Compiled — `tok` | 0.115 | 0.208 | 0.190 | 0.309 | 0.352 | 0.398 | 0.563 |
| Compiled — `model_heads` | 2.11 | 2.98 | **2.65** | 3.39 | **3.86** | 15.50 | 19.41 |
| Compiled — `route` | 0.043 | 0.052 | 0.048 | 0.062 | 0.081 | 0.110 | 0.171 |
| Compiled — `pii_validate_redact` | 0.011 | 0.024 | 0.018 | 0.046 | 0.060 | 0.087 | 0.127 |

</details>

### 3. End-to-End Proxy Load Test (`src/proxy/server.py` → Fake OpenAI Upstream)

Measured against [benchmarks/fake_upstream.py](benchmarks/fake_upstream.py) (0.0 ms artificial delay, 6 SSE chunks when `stream=true`, `TCP_NODELAY` enabled). Per 300-request pass: 285 forwarded (`HTTP 200`, 1,160 total upstream requests), 15 blocked (`HTTP 400`), 0 errors.

<p align="center">
  <img src="img/proxy_load_benchmarks.svg" alt="End-to-End Proxy Load Test Latency Quantiles and Throughput" width="900" />
</p>

| Scenario | Duration | RPS | Overall p50 | Overall p95 | Overall p99 | Source |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `stream=false`, conc=1 | 2.20 s | **136.5** | **6.69 ms** | **8.73 ms** | 19.46 ms | [JSON](benchmarks/latency_report.json#L186-L225) |
| `stream=false`, conc=4 | 2.53 s | 118.6 | 30.16 ms | 65.90 ms | 75.83 ms | [JSON](benchmarks/latency_report.json#L226-L265) |
| `stream=true`, conc=1 | 3.35 s | 89.6 | 10.86 ms | 14.78 ms | 15.98 ms | [JSON](benchmarks/latency_report.json#L266-L325) |
| `stream=true`, conc=4 | 3.25 s | 92.3 | 43.59 ms | 48.58 ms | 50.87 ms | [JSON](benchmarks/latency_report.json#L326-L386) |

<details>
<summary>Proxy Load Breakdown: min/mean/max, Allowed 200, Blocked 400 &amp; Streaming TTFT (all values in ms)</summary>

| Scenario | min / mean / max | Allowed 200 (p50 / p95 / p99) | Blocked 400 (p50 / p95 / p99) | Stream TTFT 200 (p50 / p95 / p99) |
| :--- | :---: | :---: | :---: | :---: |
| `stream=false`, c=1 | 4.45 / 7.31 / 29.63 | 6.73 / 8.78 / 20.57 | 5.39 / 6.68 / 7.53 | — |
| `stream=false`, c=4 | 16.19 / 33.55 / 86.17 | 30.34 / 65.88 / 76.28 | 27.36 / 49.47 / 69.65 | — |
| `stream=true`, c=1 | 4.62 / 11.12 / 17.99 | 10.92 / 14.79 / 16.06 | 6.09 / 9.73 / 10.36 | **8.31 / 12.27 / 13.04** |
| `stream=true`, c=4 | 17.44 / 43.15 / 53.15 | 43.74 / 48.59 / 50.92 | 35.96 / 38.15 / 38.92 | 39.86 / 44.77 / 46.85 |

</details>

---

## Per-Head Evaluation Metrics

GLaDOS executes all three modular heads in a single frozen-backbone pass with zero cross-head drift. Full training iterations, dataset splits ([docs/DATASETS.md](docs/DATASETS.md)), and per-category breakdowns live in each head's dedicated report:

<p align="center">
  <img src="img/head_metrics.svg" alt="GLaDOS Per-Head Evaluation Metrics" width="900" />
</p>

| Head | Task & Architecture | Held-Out Test & Curated Metrics | Detailed Report |
| :--- | :--- | :--- | :--- |
| **Head 1 — Security** | 2-class prompt injection & illicit detector (`768 → 256 → 2`) | **98.13%** Acc · **0.9806** Macro F1 · **0.47%** FPR (`n=3,209`); **97.0%** on `/1` dry-run | [HEAD1_SECURITY.md](docs/HEAD1_SECURITY.md) |
| **Head 2 — 5D Router** | 5D continuous complexity MLP (`768 → 256 → 5`) + NumPy `ModelRouter` | **0.0713** MAE · **0.8698** Mean Pearson `r` (`n=2,800`); **81.6%** tier match (`/2`); **0.01 ms** route | [HEAD2_ROUTING.md](docs/HEAD2_ROUTING.md) |
| **Head 3 — PII NER** | 7-layer `ScalarMix` + 2-layer `Conv1d` 12-class IO + `PIIValidator` | **0.8990** Micro F1 · **0.8676** Macro F1 · **6.35%** Clean-Neg FPR (`n=3,900`, 11 types) | [HEAD3_PII.md](docs/HEAD3_PII.md) |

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
img/
  title.svg                        # Project logo banner
```

---

## Quickstart

*WSL / Linux setup with `uv`:*

```bash
# 1. Sync environment (CUDA 13.0 PyTorch on Linux/Windows)
uv sync --extra dev

# 2. Prepare the 40/40/20 security corpus and train Head 1
python src/training/security/prepare_data_security.py
python src/training/security/train_head1.py

# 3. Distill Head 2 routing datasets and train RouterHead on frozen Head 1 backbone
python src/training/routing/prepare_data_routing.py
python src/training/routing/train_head2.py

# 4. Prepare/map the 26k PII corpus and train Head 3 on the frozen Head 2 checkpoint
python src/training/pii/prepare_data_pii.py
python src/training/pii/map_and_split_pii.py
python src/training/pii/train_head3.py

# 5. Run separated dry-run suites (/1, /2, /3) or interactive shell on the unified checkpoint
python benchmarks/dry_run_suite.py --checkpoint 0 --suite

# 6. Smoke-test ModelRouter (< 0.015 ms per route) & unified GlaDosPipeline inference
python src/router.py
python src/inference.py --checkpoint 0 --prompt "Review PR #42 and email alice@acme.com"

# 7. Run Eager vs Compiled + E2E Proxy Load Benchmarks
python benchmarks/latency_benchmarks.py
```

---

## Documentation

- **[Head 1 Engineering Report](docs/HEAD1_SECURITY.md):** Design justifications, dataset iteration history (`Iteration 1 -> 4`), and held-out & curated benchmarks.
- **[Head 2 & Router Engineering Report](docs/HEAD2_ROUTING.md):** 5D complexity distillation, frozen-backbone training results, and empirical RouteLLM calibration.
- **[Head 3 PII Engineering Report](docs/HEAD3_PII.md):** 12-class `IO` tagging, 7-layer `ScalarMix`, `PIIValidator` rules, and held-out/dry-run benchmarks.
- **[Dataset Documentation](docs/DATASETS.md):** Sources, filtering/canonicalization rules, and splits across Heads 1, 2, and 3.
