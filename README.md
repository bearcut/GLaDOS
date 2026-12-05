# GlaDos — Zero-Latency AI Security & Routing Gateway

> **Non-Autoregressive Inspection Proxy & Intelligence-Tier Router for LLM Gateways**

| Target SLA | Backbone Model | Architecture | Unified Head 1 + 2 Footprint & Latency |
| :---: | :---: | :---: | :---: |
| **< 10.0 ms** (compiled / batched) | `jhu-clsp/mmbert-base` (BF16) | Shared Encoder + 3 Modular Heads | `631.1 MB` VRAM · `0.975 ms/prompt` (`bs=32`) |

---

## Project Goal

**GlaDos** is a non-autoregressive security firewall and compute-tier router designed to sit directly in front of LLM inference endpoints.

Autoregressive "LLM-as-a-Judge" guardrails (e.g., Llama-Guard) inspect traffic sequentially, adding **300–800 ms** of latency and doubling compute cost per request. GlaDos replaces sequential token generation with a **single parallel encoder pass** (`jhu-clsp/mmbert-base`) paired with lightweight task heads reading the shared hidden states:

1. **Head 1 — Text Security (`SecurityHead`, Complete):** Detects text-based prompt injections (direct overrides, confidential/system-prompt extraction, Base64/Hex/Rot13/URL-obfuscated attacks) and direct illicit user requests while preserving benign code/CLI and sensitive-topic prompts.
2. **Head 2 — 5D Complexity Router (`RouterHead` + `ModelRouter`, Complete):** Predicts 5 continuous prompt complexity dimensions (`creativity_scope`, `reasoning`, `constraint_ct`, `domain_knowledge`, `contextual_knowledge`) from `[CLS]` and routes requests across downstream LLMs via asymmetric capability-deficit + log-cost optimization.
3. **Head 3 — Token-Level PII & Secret Redaction (`PIINERHead`, Planned):** Flags sensitive tokens (API keys, emails, identity numbers) across sequence embeddings (`BIO` tags) and safeguards streaming SSE responses via a dual-tier output ring buffer.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Incoming Request"] --> B["PreTokenizerNormalizer\n(Entropy Scan & Decode:\nBase64 / Hex / URL / Rot13)"]
    B --> C["MMBertBackbone\n(jhu-clsp/mmbert-base, BF16)"]

    C -->|"[CLS] [:, 0, :]"| D1["Head 1: SecurityHead\n(Benign vs. Unsafe @ thresh=0.845)"]
    C -->|"[CLS] [:, 0, :]"| D2["Head 2: RouterHead + ModelRouter\n(5D Complexity -> Tiered LLM)"]
    C -->|"Tokens [:, :, :]"| D3["Head 3: PIINERHead\n(Planned — BIO Sequence NER)"]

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
| **Dry-Run & Curated Suite** | **Implemented** | [benchmarks/dry_run_suite.py](benchmarks/dry_run_suite.py) + [benchmarks/curated_cases.py](benchmarks/curated_cases.py) — supports Head 1 + Head 2 unified checkpoints, `/lambda`, `/models`, `/reload_models`, `/threshold`, buffer/batch benchmarking, and 150 regression cases (`1,025.7 prompts/s` combined). |
| **Head 3: PII NER** | **Stub** | [src/models/pii_ner_head.py](src/models/pii_ner_head.py) — BIO subword alignment & dataset prep pending. |
| **Multi-Task / Unified Pipeline** | **Heads 1 & 2 Active** | Head 2 trains cleanly on the frozen Head 1 checkpoint (`0%` security drift); [src/training/dataset.py](src/training/dataset.py) provides `MultiTaskSecurityDataset` and `RoutingDataset`. |
| **FastAPI Proxy & Output Ring Buffer** | **Stub** | [src/proxy/server.py](src/proxy/server.py) and [src/proxy/ring_buffer.py](src/proxy/ring_buffer.py). |
| **Single-Request `<10ms` Optimization** | **Planned** | [benchmarks/latency_arena.py](benchmarks/latency_arena.py) — `torch.compile` CUDA Graphs / ONNX Runtime / TensorRT export for `batch=1` `< 10 ms` latency (current eager `batch=1` is ~`29–32 ms`). |

---

## Repository Structure

```text
configs/
  config.yaml                      # Model, normalizer, head, Head 1 & Head 2 training config
  models.yaml                      # Enabled LLM registry, pricing, capabilities & routing weights
docs/
  DATASETS.md                      # Active Head 1 dataset inventory & splits
  HEAD1_SECURITY.md                # Head 1 engineering report, decisions & benchmarks
  HEAD2_ROUTING.md                 # Head 2 distillation, evaluation & router calibration report
src/
  router.py                        # Vectorized asymmetric-deficit + log-cost ModelRouter
  models/
    _config.py                     # Shared YAML config & dtype resolution
    mmbert.py                      # MMBertBackbone (shared encoder)
    security_head.py               # SecurityHead (Head 1: Benign vs. Unsafe)
    router_head.py                 # RouterHead (Head 2: 5D continuous complexity regression)
    pii_ner_head.py                # PIINERHead stub (Head 3)
  preprocessor/
    normalizer.py                  # PreTokenizerNormalizer (Base64/Hex/URL/Rot13)
  training/
    dataset.py                     # Security & Routing datasets, dynamic collators & splits
    security/
      prepare_data_security.py     # 40/40/20 text + benign code/CLI dataset builder
      train_head1.py               # Two-phase BF16 trainer, FPR selector & calibrator
    routing/
      prepare_data_routing.py      # Teacher distillation, 5-bin stratification & RouteLLM split
      train_head2.py               # Frozen-backbone Head 2 trainer & unified checkpointer
  proxy/
    ring_buffer.py                 # OutputRingBuffer stub
    server.py                      # FastAPI proxy stub
benchmarks/
  curated_cases.py                 # 150 unique text-security regression cases
  dry_run_suite.py                 # Interactive & CLI suite grading Head 1, Head 2 & ModelRouter
  latency_arena.py                 # ONNX/TensorRT benchmark stub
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

# 4. Run the curated dry-run suite + ModelRouter on the unified Head 1 + Head 2 checkpoint
.venv/bin/python benchmarks/dry_run_suite.py \
  --checkpoint checkpoints/head2_routing/head2_routing_mmbert-base_20261205_014820_bs32_e5_e5_mae-0.0697_r-0.8788.pt \
  --suite

# 5. Smoke-test ModelRouter standalone (< 0.015 ms per route)
.venv/bin/python src/router.py
```

---

## Documentation

- **[Head 1 Engineering Report](docs/HEAD1_SECURITY.md):** Design justifications, dataset iteration history (`Iteration 1 -> 4`), and held-out & curated benchmarks.
- **[Head 2 & Router Engineering Report](docs/HEAD2_ROUTING.md):** 5D complexity distillation, frozen-backbone training results, and empirical RouteLLM calibration.
- **[Dataset Documentation](docs/DATASETS.md):** Sources, filtering rules, and splits used for the security corpus.
