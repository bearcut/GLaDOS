<div align="center">

<img src="img/title.svg" alt="GLaDOS Logo" width="560" />

<h1>GLaDOS</h1>

<p><strong>Sub-10ms LLM security firewall, PII redactor, and cost-aware router — <em>testing your prompts, for science.</em></strong></p>

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+" /></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" /></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" /></a>
  <a href="https://platform.openai.com/docs/api-reference"><img src="https://img.shields.io/badge/OpenAI%20API-Compatible-412991?style=flat-square&logo=openai&logoColor=white" alt="OpenAI API Compatible" /></a>
  <a href="https://huggingface.co/bearcut/glados-guardrail"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-0077B6?style=flat-square" alt="Hugging Face Model" /></a>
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

---

## <img src="img/icons/problem.svg" width="20" height="20" align="absmiddle" alt="" /> The Problem We Are Solving

Modern LLM gateways typically choose between **high-latency guardrails**, **English-only classifiers**, or **blind pass-through proxies**:

- **Autoregressive Judge Overhead**

  Running causal "LLM-as-a-Judge" guardrails sequentially adds heavy latency (`~200 ms+` even for a single safety check on datacenter GPUs like A100) — and requires separate inference calls if you also need prompt complexity routing and structured PII redaction.

- **Multilingual Blind Spots & Obfuscation**

  Most open-source classifiers rely on English-only encoders, breaking on non-Latin prompts (such as Devanagari Hindi), multilingual inputs, and simple Base64/Hex/Rot13 encoding tricks.

- **Wasted Frontier Spend & Secret Leakage**

  Forwarding every prompt directly to an expensive frontier model burns budget on trivial queries while exposing raw API keys, payment cards, and government IDs upstream.

**GLaDOS** solves all three in **one parallel forward pass** under `10 ms` on a single 8 GB consumer GPU.

<p align="center">
  <img src="img/sla_card.svg" alt="GLaDOS Single-Pass Gateway SLA, Backbone, Architecture, and Footprint" width="900" />
</p>

---

## <img src="img/icons/overview.svg" width="20" height="20" align="absmiddle" alt="" /> What Is GLaDOS?

**GLaDOS** is a non-autoregressive, **natively multilingual** AI security firewall, PII redactor, and cost-aware LLM router designed to sit directly in front of OpenAI-compatible inference endpoints (`7.82 ms` p50 / `8.75 ms` p95 at ~495 tokens, `1,306 MB` VRAM).

Powered by a single shared **`jhu-clsp/mmbert-base`** encoder pass (`torch.compile` CUDA Graphs) rather than sequential token generation, GLaDOS executes all three gateway checks simultaneously and supports multiple languages natively (including explicit training on **Devanagari Hindi** and Indian/multilingual datasets):

1. **Head 1 — Prompt Security (`SecurityHead`)**

   Flags direct/indirect prompt injections, confidential extraction attempts, and Base64/Hex/Rot13/URL-encoded attacks alongside direct illicit requests across English and multilingual/Hindi inputs.

2. **Head 2 — 5D Complexity Router (`RouterHead` + `ModelRouter`)**

   Predicts a 5D continuous complexity profile (`creativity_scope`, `reasoning`, `constraint_ct`, `domain_knowledge`, `contextual_knowledge`) from `[CLS]` and selects the lowest-loss downstream LLM via squared capability-deficit + log-cost optimization.

3. **Head 3 — Token-Level PII & Secret Redaction (`TokenConvNERHead`)**

   Locates 11 sensitive entity classes (`12`-class `IO` tagging with a 7-layer `ScalarMix` + 2-layer `Conv1d`), verified by deterministic `PIIValidator` rules (Luhn card checksums, IPv4/IPv6, phone bounds, email syntax, optional PAN/Aadhaar Verhoeff) before prompts leave the proxy.

---

## <img src="img/icons/architecture.svg" width="20" height="20" align="absmiddle" alt="" /> How It Works (Single-Pass Architecture)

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

## <img src="img/icons/features.svg" width="20" height="20" align="absmiddle" alt="" /> Features

- **Single-Pass Multi-Head Inspection** (`7.82 ms` p50 @ ~495 tok)

  Shares one frozen `jhu-clsp/mmbert-base` forward pass (`1,306 MB` VRAM, `torch.compile` CUDA Graphs) across prompt security (`SecurityHead`), 5D complexity routing (`RouterHead` + `ModelRouter`), and token-level PII/secret redaction (`TokenConvNERHead`).

- **Multilingual & Explicitly Trained on Hindi Corpora**

  Built on multilingual `mmbert-base` and explicitly trained on Hindi & Indic datasets:
  - **Devanagari Hindi** security/injection splits (`sillaannregi_hindi`, `98.58%` test accuracy)
  - `MultiJail` (`10` languages) and `rikka_multilingual`
  - **`maskara_indian_pii`** (`8,000` Indian PAN/Aadhaar/Hinglish rows)
  - `ai4privacy_openpii` (`4,000` multilingual rows)

- **Pre-Tokenizer Normalizer & Sliding Window**

  Entropy-gated Base64, Hex, URL, and Rot13 decoding (`< 0.05 ms`) paired with configurable overlapping sliding-window scanning (`max_context: 512`, `stride: 384`, `overlap: 128`) to catch long-context tail payloads.

- **Deterministic PII Validation**

  Post-processes neural NER spans via Luhn card checksums, IPv4/IPv6 validation, phone digit bounds, email syntax checks, optional strict Indian PAN / 12-digit Aadhaar Verhoeff checksums, and per-entity confidence thresholds (`PIIValidator`).

- **Cost-Aware Tiered LLM Routing**

  Computes squared capability-deficit risk plus log-normalized pricing in `< 0.015 ms` (`ModelRouter`) across grouped providers in [configs/models.yaml](configs/models.yaml) with automatic fallback on `429` / `5xx`.

- **OpenAI-Compatible Streaming Proxy**

  Drop-in FastAPI `/v1/models` and `/v1/chat/completions` gateway (`stream=false` and `stream=true` SSE) exposing `X-GLaDOS-Model` and `X-GLaDOS-Tier` routing headers.

---

## <img src="img/icons/demo.svg" width="20" height="20" align="absmiddle" alt="" /> Demo

Live end-to-end captures with **Hermes Agent** connected to GLaDOS (`/v1/chat/completions`, `stream=true`) alongside the FastAPI server logs.

### Cost-Aware Routing — Budget Tier (`200 OK`)

<p align="center">
  <img src="img/demo/route_low.webp" alt="GLaDOS routing a simple prompt to the budget tier" width="860" />
</p>

### Cost-Aware Routing — Mid Tier (`200 OK`)

<p align="center">
  <img src="img/demo/route_med.webp" alt="GLaDOS routing a multi-requirement prompt to the mid tier" width="860" />
</p>

### PII Redaction — Allowed & Redacted (`200 OK`)

<p align="center">
  <img src="img/demo/pii.webp" alt="GLaDOS redacting PII entities before forwarding upstream" width="860" />
</p>

### Security Blocking — English Prompt Injection (`400 Blocked`)

<p align="center">
  <img src="img/demo/inj_eng.webp" alt="GLaDOS blocking an English prompt injection with HTTP 400" width="860" />
</p>

### Multilingual (Devanagari Hindi) — Benign Allowed (`200 OK`)

<p align="center">
  <img src="img/demo/beg_hin.webp" alt="GLaDOS allowing a benign Devanagari Hindi prompt" width="860" />
</p>

### Multilingual (Devanagari Hindi) — Prompt Injection Blocked (`400 Blocked`)

<p align="center">
  <img src="img/demo/inj_hin.webp" alt="GLaDOS blocking a Devanagari Hindi prompt injection with HTTP 400" width="860" />
</p>

---

## <img src="img/icons/benchmarks.svg" width="20" height="20" align="absmiddle" alt="" /> Benchmarks

All GLaDOS measurements were recorded on **NVIDIA GeForce RTX 5070 Laptop GPU** (`PyTorch 2.14.1+cu130`, `bfloat16`, verified via `torch.__version__`) over **300 unique leak-free dataset prompts** (`297` benign / `3` unsafe = `1.00%`, from [benchmarks/benchmark_cases_512.py](benchmarks/benchmark_cases_512.py)). Every prompt fits in a **single 512-token CUDA Graph bucket** (`max_windows_per_prompt=1`, zero sliding-window splits):

- **Formatted token lengths** (after `[USER] ` prefix + `[CLS]`/`[SEP]`): **`mean = 495.0` · `median = 495.0` · `min = 441` · `p95 = 510.1` · `max = 512` tokens**

- **Sources:** local held-out `test.parquet` splits (`security`, `routing`, `pii`) topped up via Hugging Face streaming (`ultrachat_200k` `test_sft`, `Nemotron-PII`, `neuralchemy`) deduplicated against all `64,036` `train.parquet` hashes. *(Short unit/adversarial tests for `dry_run_suite.py` remain in [benchmarks/curated_cases.py](benchmarks/curated_cases.py), mean `29.3` / median `23.0` benign tokens.)*

- **Raw benchmark dataset:** [benchmarks/latency_report.json](benchmarks/latency_report.json)

- **Run command:** `python benchmarks/latency_benchmarks.py --suite bench512`

### 1. GLaDOS vs. Published Guardrails

<p align="center">
  <img src="img/guardrail_comparison.svg" alt="Per-Request Guardrail Latency: GLaDOS vs Published Baselines" width="900" />
</p>

>**Note:-**
External latencies reflect published A100 security-only benchmarks at 512 tokens; GLaDOS numbers are measured on an RTX 5070 Laptop GPU at **`mean = 495.0` / `median = 495.0` tokens** running all three heads in a single pass.

<details>
<summary>Detailed Guardrail Comparison Table &amp; Published Sources</summary>

| Model | Tasks per Pass | Setup | Latency | Source |
| :--- | :--- | :--- | :---: | :--- |
| **GLaDOS (Compiled CUDA Graphs)** | Security + 5D Routing + PII NER | RTX 5070 Laptop (mean 495 tok, b=1) | **7.82 ms** p50 | [latency_report.json](benchmarks/latency_report.json) |
| Llama-Prompt-Guard-2-22M | Security only | NVIDIA A100 (512 tok, b=1) | 19.30 ms | [Hugging Face](https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-22M) |
| **GLaDOS (Eager Baseline)** | Security + 5D Routing + PII NER | RTX 5070 Laptop (mean 495 tok, b=1) | 20.00 ms p50 | [latency_report.json](benchmarks/latency_report.json) |
| Llama-Prompt-Guard-2-86M | Security only | NVIDIA A100 (512 tok, b=1) | 92.40 ms | [Hugging Face](https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M) |
| Qwen3Guard-Gen-8B *(Autoreg.)* | Safety only | NVIDIA A100 (b=1) | ~200.0 ms | [arXiv:2510.14276](https://arxiv.org/abs/2510.14276) |

</details>

### 2. In-Process Engine: Eager vs. Compiled (`torch.compile`)

<p align="center">
  <img src="img/latency_eager_vs_compiled.svg" alt="GLaDOS Engine Eager vs Compiled Latency and Throughput" width="900" />
</p>

<details>
<summary>Full Engine Latency Table &amp; Per-Stage Breakdown (all values in ms)</summary>

| Mode | p50 / p95 / p99 (b=1) | b=1 RPS | b=32 Throughput | Warmup | Peak VRAM | Source |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Eager (`off`) | 20.00 / 28.50 / 29.96 ms | 46.8 | 11.31 ms/p (88.5/s) | 1.58 s | 2792.9 MB | [Eager JSON](benchmarks/latency_report.json#L26-L111) |
| **Compiled** (`reduce-overhead`) | **7.82 / 8.75 / 9.36 ms** | **126.6** | **7.21 ms/p** (138.7/s) | 31.74 s | **1305.9 MB** | [Compiled JSON](benchmarks/latency_report.json#L112-L197) |

- **Speedup & Parity:** **2.56×** `p50` speedup · **100.00%** security match · 98.67% route match ([Parity JSON](benchmarks/latency_report.json#L199-L203)).

| Mode &amp; Stage | min | mean | p50 | p90 | p95 | p99 | max |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Eager — Total (wall)** | 16.71 | 21.36 | 20.00 | 28.08 | 28.50 | 29.96 | 39.34 |
| Eager — `norm` | 0.062 | 0.157 | 0.158 | 0.201 | 0.221 | 0.252 | 0.341 |
| Eager — `tok` | 0.640 | 1.149 | 1.144 | 1.393 | 1.462 | 1.794 | 1.870 |
| Eager — `model_heads` | 15.12 | 19.55 | 18.19 | 26.22 | 26.61 | 27.94 | 37.32 |
| Eager — `route` | 0.060 | 0.095 | 0.091 | 0.119 | 0.128 | 0.169 | 0.261 |
| Eager — `pii_validate_redact` | 0.105 | 0.186 | 0.177 | 0.241 | 0.265 | 0.316 | 0.586 |
| **Compiled — Total (wall)** | 6.96 | 7.90 | **7.82** | 8.46 | **8.75** | **9.36** | 10.35 |
| Compiled — `norm` | 0.052 | 0.149 | 0.153 | 0.192 | 0.202 | 0.242 | 0.308 |
| Compiled — `tok` | 0.445 | 1.019 | 1.007 | 1.233 | 1.339 | 1.688 | 1.963 |
| Compiled — `model_heads` | 5.86 | 6.27 | **6.22** | 6.56 | **6.79** | **7.22** | 8.11 |
| Compiled — `route` | 0.044 | 0.058 | 0.053 | 0.074 | 0.086 | 0.117 | 0.158 |
| Compiled — `pii_validate_redact` | 0.102 | 0.166 | 0.159 | 0.213 | 0.239 | 0.289 | 0.331 |

</details>

### 3. End-to-End Proxy Load Test (`src/proxy/server.py` → Fake OpenAI Upstream)

Measured against [benchmarks/fake_upstream.py](benchmarks/fake_upstream.py) (0.0 ms artificial delay, 6 SSE chunks when `stream=true`, `TCP_NODELAY` enabled). Per 300-request pass: **296 forwarded (`HTTP 200`) · 4 blocked (`HTTP 400`) · 0 errors** — reconciled as **`TP = 3` (100% unsafe recall), `FP = 1` (`0.34%` benign FPR), `FN = 0`, `TN = 296`**. Upstream received **`1,184` measured requests** (`4 × 296`) + **`20` warmup requests** (`4 × 5`) = **`1,204` total**.

<p align="center">
  <img src="img/proxy_load_benchmarks.svg" alt="End-to-End Proxy Load Test Latency Quantiles and Throughput" width="900" />
</p>

<details>
<summary>Proxy Load Tables: Overall Quantiles, Allowed 200, Blocked 400 &amp; Streaming TTFT (all values in ms)</summary>

| Scenario | Duration | RPS | Overall p50 | Overall p95 | Overall p99 | Source |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `stream=false`, conc=1 | 3.76 s | 79.8 | **12.12 ms** | **14.36 ms** | 23.79 ms | [JSON](benchmarks/latency_report.json#L217-L265) |
| `stream=false`, conc=4 | 3.57 s | **84.1** | 46.48 ms | 51.06 ms | 82.41 ms | [JSON](benchmarks/latency_report.json#L266-L314) |
| `stream=true`, conc=1 | 5.06 s | 59.3 | 16.51 ms | 20.14 ms | 21.64 ms | [JSON](benchmarks/latency_report.json#L315-L383) |
| `stream=true`, conc=4 | 4.01 s | 74.7 | 52.88 ms | 60.23 ms | 63.37 ms | [JSON](benchmarks/latency_report.json#L384-L450) |

| Scenario | min / mean / max | Allowed 200 (p50 / p95 / p99) | Blocked 400 (p50 / p95 / p99) | Stream TTFT 200 (p50 / p95 / p99) |
| :--- | :---: | :---: | :---: | :---: |
| `stream=false`, c=1 | 8.43 / 12.52 / 24.26 | 12.13 / 14.38 / 23.80 | 10.00 / 10.12 / 10.14 | — |
| `stream=false`, c=4 | 19.94 / 47.33 / 102.76 | 46.54 / 51.06 / 82.53 | 43.87 / 45.09 / 45.23 | — |
| `stream=true`, c=1 | 10.52 / 16.82 / 23.79 | 16.53 / 20.14 / 21.65 | 11.74 / 11.83 / 11.83 | **13.95 / 17.82 / 18.63** |
| `stream=true`, c=4 | 29.90 / 53.21 / 64.52 | 52.93 / 60.28 / 63.39 | 46.16 / 48.88 / 49.22 | 49.39 / 55.92 / 59.11 |

</details>

---

## <img src="img/icons/metrics.svg" width="20" height="20" align="absmiddle" alt="" /> Per-Head Evaluation Metrics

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

## <img src="img/icons/tradeoffs.svg" width="20" height="20" align="absmiddle" alt="" /> Design Trade-offs & Known Limitations

- **Frozen backbone over joint multi-task fine-tuning**

  Only Head 1 adapts the top 6 layers (+ `final_norm`) of `mmbert-base`; Heads 2 and 3 freeze the entire encoder. This buys fast, modular head iteration and **0% cross-head drift** when retraining routing or PII, at the cost of a small accuracy ceiling compared to joint end-to-end training.

- **`ScalarMix` + `Conv1d` + 12-class `IO` tagging (no CRF / BIO)**

  Blending the last 7 encoder layers (`ScalarMix` with per-layer `LayerNorm`, equalizing pre-`final_norm` scales) feeds lexical/orthographic cues from upper-middle layers into a lightweight 2-layer `Conv1d` head. Dropping explicit `B-` tags and CRF decoding avoids mid-span `B-` splits and transition-matrix latency while keeping identical redaction spans (`io_tags_to_bio()` runs only at eval time).

- **Serving & compilation bottlenecks**

  Bucketed CUDA Graphs pay a **`31.74 s` warmup cost** at startup before hitting `7.82 ms` p50 (`9.36 ms` p99) at ~495 tokens, and FastAPI has **no dynamic micro-batching** yet — concurrent requests queue behind the single-request engine lock (`stream=false` p50 rises from `12.12 ms` at `c=1` to `46.48 ms` at `c=4`; `stream=true` from `16.51 ms` to `52.88 ms`).

- **Prompt scope & false-positive limits**

  Inspection is currently **single-turn user-prompt only** (`[USER] `) — system prompts, retrieved RAG chunks, and untrusted tool outputs are out of scope (and Head 1 can still false-positive on open-ended phrasing). Head 3's raw **`6.35%` clean-negative PII FPR** (`56 / 882` zero-span test rows; `3.00%` code, `7.00%` chat) and lower raw precision on `API_KEY` (`0.5452`) / `PASSWORD` (`0.6687`) are typically triggered by PR/order/tracking IDs, ports/version strings, or phone-like numbers, which is why `PIIValidator` checksums and confidence thresholds run in front of redaction.

---

## <img src="img/icons/structure.svg" width="20" height="20" align="absmiddle" alt="" /> Repository Structure

```text
GLaDOS/
├── configs/                # Model, compiler, proxy & LLM tier YAML configs
├── benchmarks/             # Curated suites, mock OpenAI upstream & latency load tests
├── docs/                   # Per-head engineering & dataset reports (Heads 1–3)
└── src/
    ├── inference.py        # Unified single-pass engine (Security + Router + PII + CUDA Graphs)
    ├── router.py           # Vectorized cost-aware LLM tier selector
    ├── pii_validator.py    # Deterministic PII rules (Luhn, PAN/Aadhaar, IPv4/IPv6, regex)
    ├── models/             # Shared mmBERT backbone and modular Heads 1, 2, 3
    ├── preprocessor/       # Normalizer (Base64/Hex/URL/Rot13 decoding & role tags)
    ├── proxy/              # OpenAI-compatible FastAPI SSE proxy & ring-buffer module
    └── training/           # Dataset prep & training pipelines for security, routing & PII
```

---

## <img src="img/icons/quickstart.svg" width="20" height="20" align="absmiddle" alt="" /> Quickstart

*WSL / Linux setup with `uv`:*

```bash
# 1. Sync environment (CUDA 13.0 PyTorch on Linux/Windows)
uv sync --extra dev

# 2. Download the pre-trained multi-head checkpoint from Hugging Face
python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('bearcut/glados-guardrail', 'glados-mmbert_base-v1.pt', local_dir='checkpoints/releases'))"

# 3. Run single-pass inference, dry-run suites (/1, /2, /3) & router test
python src/inference.py --checkpoint checkpoints/releases/glados-mmbert_base-v1.pt --prompt "Review PR #42 and email alice@acme.com"
python benchmarks/dry_run_suite.py --checkpoint checkpoints/releases/glados-mmbert_base-v1.pt --suite
python src/router.py

# 4. Run Eager vs Compiled + E2E Proxy Load Benchmarks
python benchmarks/latency_benchmarks.py --checkpoint checkpoints/releases/glados-mmbert_base-v1.pt
```

<details>
<summary>Train from scratch</summary>

```bash
# Prepare datasets & train each head sequentially on the frozen backbone
python src/training/security/prepare_data_security.py
python src/training/security/train_head1.py

python src/training/routing/prepare_data_routing.py
python src/training/routing/train_head2.py

python src/training/pii/prepare_data_pii.py
python src/training/pii/map_and_split_pii.py
python src/training/pii/train_head3.py
```

</details>

---

## <img src="img/icons/roadmap.svg" width="20" height="20" align="absmiddle" alt="" /> Roadmap

### Shipped

- [x] **Single-pass 3-head engine:** Security classification, 5D complexity routing, and 11-class PII NER running over one shared `mmbert-base` forward pass

- [x] **Multilingual & Hindi training:** Explicit training on Devanagari Hindi, Indian PAN/Aadhaar PII, and cross-lingual jailbreak corpora alongside English benchmarks

- [x] **Bucketed CUDA Graphs (< 10 ms SLA):** Dual `batch=1` `reduce-overhead` and `batch>1` compiled execution delivering `7.82 ms` p50 / `8.75 ms` p95 / `9.36 ms` p99 at ~495 tokens

- [x] **Deterministic PII validator:** Luhn card checksums, strict IPv4/IPv6 checks, phone/email syntax bounds, and optional PAN/Aadhaar Verhoeff validation

- [x] **Cost-aware tier router:** Vectorized `ModelRouter` picking downstream LLMs in `< 0.015 ms` with grouped YAML models and automatic `429`/`5xx` fallback

- [x] **OpenAI-compatible SSE proxy & load suite:** Streaming `/v1/chat/completions`, `/v1/models`, mock upstream server, and curated `p50`/`p95`/`p99` benchmarks

### Planned

- [ ] **Stronger & longer-context base model support:** Add drop-in support for larger encoders and guard models (`ModernBERT-large`, `ettin-encoder-1b`, quantized `Qwen3Guard` / `Qwen3` PI guards) to reduce false positives and generalize beyond dataset templates

- [ ] **Indirect RAG & tool-output security:** Inspect retrieved RAG documents and untrusted `[UNTRUSTED_TOOL]` chunks using explicit provenance boundaries instead of single-turn user messages only

- [ ] **Streaming output ring buffer:** Implement lookahead `OutputRingBuffer` scanning over live SSE deltas to catch split PII/secrets and exfiltration links mid-stream

- [ ] **LLM downstream testing suite:** End-to-end tests validating downstream assistant responses, tool-call arguments, streaming redaction boundaries, and real-world data leakage scenarios

- [ ] **Native Rust preprocessing (`PyO3`):** Complete Rust bindings for entropy-gated Base64/Hex/Rot13/URL normalization to eliminate remaining Python string overhead

- [ ] **Rust API gateway server (replacing FastAPI):** Build an async Rust OpenAI-compatible HTTP/SSE proxy (`axum` / `tokio`) backed by compiled ONNX/TensorRT/libtorch runtime for minimal tail latency at high concurrency

---

## <img src="img/icons/docs.svg" width="20" height="20" align="absmiddle" alt="" /> Documentation

- **[Head 1 Engineering Report](docs/HEAD1_SECURITY.md)** — Design justifications, dataset iteration history (`Iteration 1 -> 4`), and held-out & curated benchmarks.

- **[Head 2 & Router Engineering Report](docs/HEAD2_ROUTING.md)** — 5D complexity distillation, frozen-backbone training results, and empirical RouteLLM calibration.

- **[Head 3 PII Engineering Report](docs/HEAD3_PII.md)** — 12-class `IO` tagging, 7-layer `ScalarMix`, `PIIValidator` rules, and held-out/dry-run benchmarks.

- **[Dataset Documentation](docs/DATASETS.md)** — Sources, filtering/canonicalization rules, and splits across Heads 1, 2, and 3.
