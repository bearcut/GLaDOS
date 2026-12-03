# GlaDos — Zero-Latency AI Security & Routing Gateway

> **Non-Autoregressive Inspection Proxy & Intelligence-Tier Router for LLM Gateways**

| Target SLA | Backbone Model | Architecture | Head 1 Footprint & Latency |
| :---: | :---: | :---: | :---: |
| **< 10.0 ms** (compiled / batched) | `jhu-clsp/mmbert-base` (BF16) | Shared Encoder + 3 Modular Heads | `630.3 MB` VRAM · `2.25 ms/prompt` (`bs=32`) |

---

## Project Goal

**GlaDos** is a non-autoregressive security firewall and compute-tier router designed to sit directly in front of LLM inference endpoints.

Autoregressive "LLM-as-a-Judge" guardrails (e.g., Llama-Guard) inspect traffic sequentially, adding **300–800 ms** of latency and doubling compute cost per request. GlaDos replaces sequential token generation with a **single parallel encoder pass** (`jhu-clsp/mmbert-base`) paired with lightweight task heads reading the shared hidden states:

1. **Head 1 — Text Security (`SecurityHead`, Complete):** Detects text-based prompt injections (direct overrides, confidential/system-prompt extraction, Base64/Hex/Rot13/URL-obfuscated attacks) and direct illicit user requests.
2. **Head 2 — Intelligence-Tier Router (`RouterHead`, Planned):** Routes requests across fast/cheap vs. deep-reasoning downstream LLMs from the shared `[CLS]` embedding.
3. **Head 3 — Token-Level PII & Secret Redaction (`PIINERHead`, Planned):** Flags sensitive tokens (API keys, emails, identity numbers) across sequence embeddings (`BIO` tags) and safeguards streaming SSE responses via a dual-tier output ring buffer.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Incoming Request"] --> B["PreTokenizerNormalizer\n(Entropy Scan & Decode:\nBase64 / Hex / URL / Rot13)"]
    B --> C["MMBertBackbone\n(jhu-clsp/mmbert-base, BF16)"]

    C -->|"[CLS] [:, 0, :]"| D1["Head 1: SecurityHead\n(Benign vs. Unsafe @ thresh=0.80)"]
    C -->|"[CLS] [:, 0, :]"| D2["Head 2: RouterHead\n(Planned — Tier 0 / 1 / 2)"]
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
| **Head 1: Security (`SecurityHead`)** | **Trained & Benchmarked** | [src/models/security_head.py](src/models/security_head.py) — `768 -> 256 -> GELU -> LayerNorm -> Dropout(0.1) -> 2`, trained with [src/training/train_head1.py](src/training/train_head1.py) on a `40/40/20` text-only corpus (`18,181` train / `3,209` test).<br>Final checkpoint (`20261204_000625`, `bfloat16`, `586 MB`): **`98.13%` test acc / `0.47%` test FPR** `@ 0.50`; **`143/150 (95.3%)`** on curated suite `@ 0.80` (`2.247 ms/prompt`, `445.0 prompts/s`). |
| **Dry-Run & Curated Suite** | **Implemented** | [benchmarks/dry_run_suite.py](benchmarks/dry_run_suite.py) + [benchmarks/curated_cases.py](benchmarks/curated_cases.py) — supports base model & checkpoint hot-swapping, threshold tuning, buffer/batch benchmarking, and 150 real-world regression cases. |
| **Head 2: Tier Router** | **Stub** | [src/models/router_head.py](src/models/router_head.py) — dataset prep & head implementation next. |
| **Head 3: PII NER** | **Stub** | [src/models/pii_ner_head.py](src/models/pii_ner_head.py) — BIO subword alignment & dataset prep pending. |
| **Multi-Task Trainer** | **Pending Heads 2 & 3** | [src/training/dataset.py](src/training/dataset.py) already reserves `ignore_index=-100` fields; joint 3-head training to follow Heads 2 & 3. |
| **FastAPI Proxy & Output Ring Buffer** | **Stub** | [src/proxy/server.py](src/proxy/server.py) and [src/proxy/ring_buffer.py](src/proxy/ring_buffer.py). |
| **Single-Request `<10ms` Optimization** | **Planned** | [benchmarks/latency_arena.py](benchmarks/latency_arena.py) — `torch.compile` CUDA Graphs / ONNX Runtime / TensorRT export for `batch=1` `< 10 ms` latency (current eager `batch=1` is ~`29–32 ms`). |

---

## Repository Structure

```text
configs/
  config.yaml                      # Model, normalizer, head, and training configuration
docs/
  DATASETS.md                      # Active Head 1 dataset inventory & splits
  HEAD1_SECURITY.md                # Head 1 engineering report, decisions & benchmarks
src/
  models/
    _config.py                     # Shared YAML config & dtype resolution
    mmbert.py                      # MMBertBackbone (shared encoder)
    security_head.py               # SecurityHead (Head 1: Benign vs. Unsafe)
    router_head.py                 # RouterHead stub (Head 2)
    pii_ner_head.py                # PIINERHead stub (Head 3)
  preprocessor/
    normalizer.py                  # PreTokenizerNormalizer (Base64/Hex/URL/Rot13)
  training/
    dataset.py                     # MultiTaskSecurityDataset, dynamic collator & splits
    train_head1.py                 # Two-phase BF16 trainer, FPR selector & calibrator
    security/
      prepare_data_security.py     # 40/40/20 text-only dataset builder
  proxy/
    ring_buffer.py                 # OutputRingBuffer stub
    server.py                      # FastAPI proxy stub
benchmarks/
  curated_cases.py                 # 150 unique text-security regression cases
  dry_run_suite.py                 # Interactive & CLI dry-run suite for base/checkpoints
  latency_arena.py                 # ONNX/TensorRT benchmark stub
```

---

## Quickstart (WSL / Linux with `uv`)

```bash
# 1. Sync environment (CUDA 13.0 PyTorch on Linux/Windows)
uv sync --extra dev

# 2. Prepare the 40/40/20 text security corpus (train.parquet / test.parquet)
.venv/bin/python src/training/security/prepare_data_security.py

# 3. Train Head 1 (two-phase BF16 with FPR-constrained selection & val calibration)
.venv/bin/python src/training/train_head1.py

# 4. Run the 150-case curated suite or interactive REPL at threshold 0.80
.venv/bin/python benchmarks/dry_run_suite.py \
  --checkpoint checkpoints/head1_security/head1_security_mmbert-base_20261204_000625_cw1.75-1.0_ls0.01_bs32_p1e2-p2e4_p2e2_f1-0.9846_fpr-0.0041.pt \
  --threshold 0.80 \
  --suite
```

---

## Documentation

- **[Head 1 Engineering Report](docs/HEAD1_SECURITY.md):** Design justifications, dataset iteration history (`Iteration 1 -> 4`), and final held-out & curated benchmarks.
- **[Dataset Documentation](docs/DATASETS.md):** Sources, filtering rules, and splits used for the `40/40/20` text security corpus.
