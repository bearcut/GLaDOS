# Head 3: Token-Level PII & Secret Redaction (`TokenConvNERHead`)

> [!NOTE]
> Head 3 is trained on top of the **frozen Head 2 unified backbone checkpoint** (`head2_routing_mmbert-base_20261205_014820_bs32_e5_e5_mae-0.0697_r-0.8788.pt`, which itself preserves frozen Head 1 weights). By keeping the shared encoder frozen, Head 3 adds zero drift to Head 1 security probabilities or Head 2 routing vectors while executing in the same single forward pass.

---

## 1. Scope & Role

Head 3 (`TokenConvNERHead` in [src/models/pii_ner_head.py](../src/models/pii_ner_head.py)) performs token-level Named Entity Recognition (NER) across all sequence positions `[B, L, 768]` to locate and classify 11 PII and secret categories before prompts are dispatched or responses leave the proxy:

| Entity Class | Examples Covered | Validation Strategy (`PIIValidator`) |
| :--- | :--- | :--- |
| `API_KEY` | Cloud keys, bearer secrets, `sk-*`, `AKIA*` tokens | Confidence-gated span extraction |
| `EMAIL` | Personal and corporate email addresses | Regex (`@` + dotted domain; rejects stray `@handle`) |
| `PHONE` | International & Indian phone numbers (`+91 ...`, spaces/hyphens) | `7–15` digit count filter (rejects 4-digit years/ports) |
| `PERSON` | Full names, first/last names, multilingual names | Confidence threshold (`>= 0.70`) |
| `CREDIT_CARD` | 13–19 digit payment cards (spaced or contiguous) | **Luhn checksum** + `13–19` digit check |
| `GOV_ID` | PAN, Aadhaar, SSN, passport, driver's license IDs | Format sanity (optional strict PAN regex / Aadhaar Verhoeff) |
| `ADDRESS` | Street addresses, cities, postal codes, residences | Confidence threshold (`>= 0.70`) |
| `FINANCIAL_ID` | IBAN, IFSC, SWIFT/BIC, bank account & routing numbers | Confidence-gated span extraction |
| `IP_ADDRESS` | IPv4 / IPv6 host addresses | Strict IPv4 (`0–255` octets) / IPv6 check (rejects semver) |
| `DOB` | Dates of birth in numeric or natural-language formats | Confidence-gated span extraction |
| `PASSWORD` | Plaintext credentials, PINs, passphrases | Confidence threshold (`>= 0.70`) |

---

## 2. Architectural & Training Decisions

### 2.1. 12-Class `IO` Tagging Scheme (With Evaluation-Time `IO -> BIO` Conversion)
- Instead of 23-class `BIO` (`O` + `B-`/`I-` per entity), Head 3 predicts **12 `IO` classes** (`O` + one `I-<TYPE>` class per entity).
- Dropping explicit `B-` predictions prevents mid-entity `B-` breaks inside multi-token spans (e.g. hyphenated IDs or spaced phone numbers) while retaining identical redaction boundaries (`io_tags_to_bio()` promotes the first token of each contiguous `I-<TYPE>` run to `B-<TYPE>` at evaluation time for strict `seqeval` IOB2 scoring).

### 2.2. 7-Layer `ScalarMix` Over ModernBERT Hidden States
- Head 3 extracts hidden representations via `output_hidden_states=True` and mixes the last 7 encoder layers (`layers -7..-1`) using a learnable `ScalarMix(num_layers=7, do_layer_norm=True)`.
- Per-layer `LayerNorm` inside `ScalarMix` equalizes pre-`final_norm` hidden states (`std ~ 95` in ModernBERT layers `-7..-2` vs `std ~ 1.59` after `final_norm` in layer `-1`), letting token-level lexical/orthographic features in upper-middle layers contribute without scale dominance.
- Trained scalar mixture (`gamma = 1.09375`, checkpoint `20261209_222110`): `[0.1429, 0.1412, 0.1440, 0.1389, 0.1452, 0.1486, 0.1391]` (layer `-2` receives the highest weight at `0.1486`).

### 2.3. 2-Layer Local-Context `TokenConvNERHead`
After `ScalarMix`:
1. `LayerNorm(768)` -> `Dropout(0.1)`
2. Zero-mask padding positions (`x * attention_mask.unsqueeze(-1)`) before convolution
3. `Conv1d(768, 256, kernel_size=3, padding=1)` -> `GELU` -> `Dropout(0.1)`
4. `Conv1d(256, 256, kernel_size=3, padding=1)` -> `GELU` -> `Dropout(0.1)`
5. `Linear(256, 12)` producing raw token logits `[B, L, 12]`

### 2.4. Subword Alignment & Whitespace-Gap Span Merging
- Inputs use the exact `[USER] ` structural prefix used by Heads 1 & 2 (`span.start += 7`, `span.end += 7`, `max_length=512`, Gemma-2 SentencePiece whitespace trimming on `(tok_start, tok_end)`).
- Because SentencePiece emits standalone whitespace tokens (e.g. `'▁'`) before digit runs like `+91 98765 43210` or `4829 1920 3847`, an internal pure-whitespace token inside a span previously risked breaking entities into `O`. Post-processing (`extract_pii_entities` in [src/pii_validator.py](../src/pii_validator.py)) merges adjacent candidate spans sharing the same label when the gap between them is whitespace-only (`text[prev.end:curr.start].strip() == ""`), while alignment resolves overlapping raw spans cleanly (`201` overlaps resolved across the dataset).

### 2.5. Per-Label Dampened Class Weighting
- Training loss uses `CrossEntropyLoss(ignore_index=-100)` weighted **per canonical entity label** rather than raw split BIO token counts:
  - `O = 0.5`
  - Rare classes are upweighted via clamped square-root median scaling (`[1.0, 3.0]`):
    - `I-API_KEY`, `I-EMAIL`, `I-PHONE`, `I-PERSON`, `I-GOV_ID`, `I-ADDRESS`: `1.0000`
    - `I-IP_ADDRESS`: `1.0830` | `I-CREDIT_CARD`: `1.2045` | `I-FINANCIAL_ID`: `1.2686` | `I-DOB`: `1.6758` | `I-PASSWORD`: `2.1446`

---

## 3. Dataset

Constructed via [src/training/pii/prepare_data_pii.py](../src/training/pii/prepare_data_pii.py) and canonicalized/split via [src/training/pii/map_and_split_pii.py](../src/training/pii/map_and_split_pii.py) (`85/15` split, **zero normalized-text-hash overlap** between train and test):

- **Total rows:** `26,000` (`22,100` train -> `19,890` train / `2,210` val; `3,900` held-out test)
- **Clean (`O`-only) rows:** `6,101` (`5,187` train / `914` test)
- **Source mix (`26,000` target):**
  - `nemotron_pii`: `10,000` (natural English prose, forms, emails)
  - `maskara_indian_pii`: `8,000` (Indian PAN/Aadhaar/Hinglish PII, API keys, hard negatives)
  - `ai4privacy_openpii`: `4,000` (multilingual / Indic scripts)
  - `clean_negative_code`: `2,000` (`O`-only developer/code prompts)
  - `clean_negative_chat`: `2,000` (`O`-only general chat prompts)
- **Label canonicalization:** `97` raw dataset labels mapped to the `11` canonical entity classes (`62,832` out-of-scope spans dropped cleanly).

---

## 4. Training & Evaluation Results

**Best Unified Checkpoint:** `checkpoints/head3_pii/head3_pii_mmbert-base_20261209_222110_bs32_e5_e4_mf1-0.8779_f1-0.9034_nfpr-0.0880.pt` (Epoch 4, `bs=32`, BF16, frozen Head 2 backbone; validation `Macro F1 = 0.8779`, `Micro F1 = 0.9034`, `CleanNeg FPR = 8.80%`).

**Held-Out Test Split (`3,900` rows, `head3_pii_mmbert-base_20261209_222110_bs32_e5_test_report.json`):**

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Strict Entity Micro F1** | **`0.8990`** | Precision `0.8600` · Recall `0.9417` |
| **Strict Entity Macro F1** | **`0.8676`** | Weighted F1 `0.9010` · Loss `0.0397` |
| **Clean-Negative FPR** | **`6.35%`** | `56 / 882` zero-span test rows (`3.00%` on code negatives, `7.00%` on chat negatives) |

| Entity | Precision | Recall | F1 | Support |
| :--- | :---: | :---: | :---: | :---: |
| `EMAIL` | `0.9406` | `0.9754` | **`0.9577`** | `1,137` |
| `PHONE` | `0.9085` | `0.9758` | **`0.9410`** | `1,527` |
| `DOB` | `0.8864` | `0.9873` | **`0.9341`** | `316` |
| `IP_ADDRESS` | `0.8869` | `0.9664` | **`0.9249`** | `357` |
| `ADDRESS` | `0.9083` | `0.9409` | **`0.9243`** | `2,063` |
| `PERSON` | `0.8884` | `0.9557` | **`0.9208`** | `2,391` |
| `CREDIT_CARD` | `0.8346` | `0.9504` | `0.8888` | `786` |
| `GOV_ID` | `0.8159` | `0.9221` | `0.8658` | `1,798` |
| `FINANCIAL_ID` | `0.7402` | `0.8062` | `0.7718` | `516` |
| `PASSWORD` | `0.6687` | `0.8606` | `0.7526` | `251` |
| `API_KEY` | `0.5452` | `0.8415` | `0.6617` | `265` |

| Source Subset | Count | Micro F1 | Macro F1 | Clean-Neg FPR |
| :--- | :---: | :---: | :---: | :---: |
| `maskara_indian_pii` | `1,202` | `0.9479` | `0.9082` | `6.91%` (`188` clean) |
| `nemotron_pii` | `1,497` | `0.8934` | `0.8598` | `15.38%` (`78` clean) |
| `ai4privacy_openpii` | `601` | `0.8609` | `0.5076` | `6.25%` (`16` clean) |
| `clean_negative_chat` | `300` | `—` | `—` | `7.00%` |
| `clean_negative_code` | `300` | `—` | `—` | `3.00%` |

---

## 5. Inference Post-Processing & Dry-Run Verification

The unified inference module ([src/inference.py](../src/inference.py)) pairs `GlaDosPipeline` with deterministic validation rules in [src/pii_validator.py](../src/pii_validator.py) (`PIIValidator`):

- **Luhn Checksum (`CREDIT_CARD`):** Rejects ~90% of false-positive 16-digit tracking/order numbers.
- **Strict Syntax Checks:** `IP_ADDRESS` (0–255 IPv4 octets / IPv6), `PHONE` (7–15 digits), `EMAIL` (`@` + domain dot), `GOV_ID` (length/pattern sanity, optional strict PAN/Aadhaar Verhoeff mode).
- **Confidence Gating:** `PERSON`, `ADDRESS`, and `PASSWORD` require softmax probability `>= 0.70` to redact.

On separated dry-run evaluation (`benchmarks/dry_run_suite.py --checkpoint 0`, BF16, RTX 5070 Laptop GPU, `632.6 MB` peak VRAM):
- **`/3` (`HEAD3_SUITE`, `36` adversarial/hard cases):** `ExactRows = 24/36 (66.7%)`, strict `Micro-F1 = 0.6607`, `Macro-F1 = 0.6255`, `CleanNeg-FPR = 7.14% (1/14)`, with `PIIValidator` filtering `23` noisy candidate spans (`EMAIL = 1.00`, `PHONE = 1.00`, `PERSON = 1.00`, `GOV_ID = 1.00`). Execution speed: `2.751 ms/prompt` (`363.5 prompts/s`).
- **Unified Single-Pass Regression (`/1`, `/2`, `/3`):**
  - Head 1 (`/1`, `n=230`, `thresh=0.84`): `97.0%` (`Benign FPR = 1.43%`, `Unsafe Recall = 94.44%`, `1.544 ms/prompt`).
  - Head 2 (`/2`, `n=38`, `lambda=0.02`): `31/38 (81.6%)` Tier Match (`2.283 ms/prompt`).
  - `GlaDosPipeline` combined throughput (`bs=32`): `0.95 ms/prompt` (`1,051.0 prompts/s`; single-prompt steady-state `18.10 ms`).

---

## 6. Known Boundaries & Next Steps

1. **`API_KEY` & `PASSWORD` Boundary Precision:** Test precision is lower on short/novel high-entropy tokens (`API_KEY = 0.5452`, `PASSWORD = 0.6687`). Adding targeted deterministic prefix regexes (`sk-`, `ghp_`, `AKIA`) alongside `PIIValidator` is a clean proxy-side improvement.
2. **512-Token Context Window (`mmbert-base`):** Adversarial prompts stuffed past `512` tokens truncate trailing payloads before tokenization; chunked sliding-window scanning should be applied in the proxy for oversized inputs.
3. **Streaming SSE Ring Buffer & Proxy:** Ready for dual-tier output ring-buffer integration so partial tokens (e.g., split credit cards or Indian `+91` numbers) are held only for the boundary window while keeping TTFT unaffected.
