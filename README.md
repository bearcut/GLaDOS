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

| Target SLA | Backbone Model | Architecture | Unified Head 1 + 2 + 3 Footprint & Latency |
| :---: | :---: | :---: | :---: |
| **< 10.0 ms** (compiled / batched) | `jhu-clsp/mmbert-base` (BF16) | Shared Encoder + 3 Modular Heads | `632.6 MB` VRAM · `0.95 ms/prompt` (`bs=32`) |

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

    D1 & D2 & D3 --> E["FastAPI SSE Proxy\n(Planned — Upstream LLM Gateway)"]
    E --> F["OutputRingBuffer\n(Planned — Aho-Corasick + Async Window)"]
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
| **Unified Inference Pipeline** | **All 3 Heads Active** | [src/inference.py](src/inference.py) (`GlaDosPipeline`) + [src/pii_validator.py](src/pii_validator.py) run single-pass Security, Routing, and Luhn/regex/confidence-validated PII redaction with `0%` Head 1/2 drift (`18.10 ms` single-prompt steady-state, `0.95 ms/prompt` at `bs=32`). |
| **FastAPI Proxy & Output Ring Buffer** | **Next Up (Stub)** | [src/proxy/server.py](src/proxy/server.py) and [src/proxy/ring_buffer.py](src/proxy/ring_buffer.py) — streaming SSE boundary redaction and HTTP proxy orchestration. |
| **Single-Request `<10ms` Optimization** | **Benchmarks Ready** | [benchmarks/latency_benchmarks.py](benchmarks/latency_benchmarks.py) + [benchmarks/fake_upstream.py](benchmarks/fake_upstream.py) — `torch.compile` inference, fake OpenAI upstream, and concurrent load generator reporting `p50` / `p95` / `p99`. |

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
    server.py                      # FastAPI proxy stub
benchmarks/
  curated_cases.py                 # Separated suites: HEAD1_SUITE (230), HEAD2_SUITE (38), HEAD3_SUITE (36)
  dry_run_suite.py                 # Interactive (/1, /2, /3) & CLI suite grading all 3 heads + router
  fake_upstream.py                 # Mock OpenAI upstream server (/v1/models & /v1/chat/completions)
  latency_benchmarks.py            # Eager vs compiled engine & concurrent proxy load benchmarks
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
.venv/bin/python src/inference.py --checkpoint 0 --batch
```

---

## Documentation

- **[Head 1 Engineering Report](docs/HEAD1_SECURITY.md):** Design justifications, dataset iteration history (`Iteration 1 -> 4`), and held-out & curated benchmarks.
- **[Head 2 & Router Engineering Report](docs/HEAD2_ROUTING.md):** 5D complexity distillation, frozen-backbone training results, and empirical RouteLLM calibration.
- **[Head 3 PII Engineering Report](docs/HEAD3_PII.md):** 12-class `IO` tagging, 7-layer `ScalarMix`, `PIIValidator` rules, and held-out/dry-run benchmarks.
- **[Dataset Documentation](docs/DATASETS.md):** Sources, filtering/canonicalization rules, and splits across Heads 1, 2, and 3.
