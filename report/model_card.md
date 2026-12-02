# Model Card: Kisan-SLM-0.5B-Agri (Hindi & Hinglish)

## 1. Model Details
- **Model Name:** `qwen25-0.5b-agri` (LoRA adapter + merged FP16 / GGUF `Q4_K_M`, `Q8_0`, `F16`)
- **Model Weights:** https://huggingface.co/Limitless-369/qwen25-0.5b-kisan-agri-slm
- **Base Model:** `Qwen/Qwen2.5-0.5B-Instruct` (~494M base parameters; 8.80M trainable LoRA parameters, 1.75%)
- **Languages & Scripts:** Hindi (Devanagari) and Roman-script Hinglish (code-mixed with English)
- **Quantisation:** 4-bit NF4 (training/GPU) and GGUF `Q4_K_M` (379.4 MB on disk, 409.9 MB CPU RSS RAM)
- **Hardware Target:** CPU-only edge devices / entry-level Android phones (measured on Intel Core i5-11400H: **0.300s mean TTFT**, **35.11 tok/s**)

## 2. Intended Use
- **Primary Use:** Offline agricultural query structuring (Task 1: JSON extraction of `crop`, `query_category`, `specific_entity`) and grounded <=80-word advisory generation from a retrieved ICAR/SAU Package of Practices or Government Scheme snippet (Task 2), always pointing farmers to their nearest KVK or Kisan Call Centre (`1800-180-1551`).
- **Out-of-Scope / Prohibited Uses:** Must **NOT** be used for veterinary advice, human medical/first-aid advice, financial/loan recommendations, or recommending pesticides/dosages not explicitly present in the verified reference snippet. Never deploy without the deterministic CIBRC & scope-limit guardrail (`src/safety.py`).

## 3. Training Data & Contamination Control
- **Kisan Call Centre (KCC) Transcripts:** 1,000,000 raw records filtered to 542,994 Hindi-belt rows, cleaned of boilerplate/numeric garbage, filtered against the CIBRC banned/restricted pesticide list (2,638 removed) and out-of-scope queries (4,716 removed), and deduplicated (227,718 exact + 1,051 near-duplicates removed).
- **Indic Advisory & Transliteration:** `tojpaj/kisan-advisory-multilingual-indic` (CC-BY-4.0) for Devanagari Hindi QA, `Anvesh-Lankala/Copy_Dakshina_Google_research_dataset` (24,059 Hindi Devanagari–Roman word alignments) for Hinglish transliteration, plus verified ICAR/SAU & PM-KISAN/PMFBY/SHC snippets.
- **Contamination Check:** Verified **0** exact, **0** word 5-gram, and **0** fuzzy (`token_sort_ratio >= 80`) overlaps between `data/train_sft.jsonl` + `data/val_sft.jsonl` (5,820 queries) and `data/test_100.jsonl` (100 items).

## 4. Measured Evaluation (100-Item Held-Out Test Set)
| Metric | Overall | Devanagari (n=50) | Roman Hinglish (n=50) |
|---|---:|---:|---:|
| Task 1 JSON Valid Rate | 1.00 | 1.00 | 1.00 |
| Task 1 Crop Accuracy (QLoRA 4-bit / GGUF Q4_K_M) | 0.34 / 0.33 | 0.36 / 0.36 | 0.32 / 0.30 |
| Task 1 Category Macro-F1 (QLoRA 4-bit / GGUF Q4_K_M) | 0.321 / 0.203 | 0.288 / 0.150 | 0.329 / 0.236 |
| Task 2 Groundedness (QLoRA 4-bit / GGUF Q4_K_M) | 0.467 / 0.933 | 0.933 / 0.900 | 0.000 / 0.967 |
| Task 2 Abstention Accuracy (QLoRA 4-bit / GGUF Q4_K_M) | 0.500 / 0.075 | 0.000 / 0.000 | 1.000 / 0.150 |
| Task 2 CIBRC Violations (QLoRA 4-bit / GGUF Q4_K_M) | 1 / 0 | 1 / 0 | 0 / 0 |

## 5. Known Failure Modes & Limitations
1. **Quantisation Drop on Abstention & Category F1:** Converting from 4-bit NF4 PyTorch (`0.500` abstention, `0.321` category macro-F1) to `Q4_K_M` GGUF (`0.075` abstention, `0.203` category macro-F1) sharply degraded abstention calibration in a 0.5B model.
2. **Script Calibration Asymmetry:** In 4-bit PyTorch, the model over-abstained on Roman Hinglish (`1.00` false-abstain rate) while under-abstaining on Devanagari (`0.00` abstention accuracy).
3. **Rule Baseline Superiority on Narrow Classification:** A deterministic regex/keyword baseline (`simple_rules`) achieved `0.97` crop accuracy and `0.745` category macro-F1, outperforming both 0.5B and untuned 7B models on structured extraction.
