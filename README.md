# Offline Hindi & Hinglish Agriculture Advisory SLM

An offline, 4-bit quantised Small Language Model (`Qwen2.5-0.5B-Instruct` + QLoRA) for Indian farmers, supporting **Devanagari Hindi** and **Roman-script Hinglish** (with mobile-typing typos and code-mixing) for:

- **Pretrained Weights & GGUF:** https://huggingface.co/Limitless-369/qwen25-0.5b-kisan-agri-slm (`lora_adapter/` + `qwen25-0.5b-agri-q4_k_m.gguf`)
1. **Task 1 — Structured Query Understanding:** Extracts `{"crop", "query_category", "specific_entity"}` JSON from noisy farmer queries.
2. **Task 2 — Grounded Advisory Generation (≤ 80 words):** Answers in the farmer's language/script strictly from a retrieved ICAR/SAU Package of Practices or Government Scheme snippet (PM-KISAN, PMFBY, Soil Health Card), abstains when unsupported or out of scope, and always includes KVK / Kisan Call Centre (`1800-180-1551`) human help inside the answer.

## Project Structure
```
├── data/
│   ├── test_100.jsonl                # 100-item held-out test set (50 Devanagari, 50 Hinglish)
│   ├── test_100_labeling_notes.md    # Annotation guidelines & breakdown
│   ├── cleaning_stats.json           # KCC cleaning, CIBRC & deduplication counts
│   └── contamination_report.json     # 0-overlap verification (exact, 5-gram, fuzzy)
├── src/
│   ├── safety.py                     # CIBRC banned/restricted pesticides & scope limits
│   ├── transliterate.py              # Dakshina + phonetic Devanagari-to-Hinglish
│   ├── knowledge_base.py             # Verified ICAR/SAU & PM-KISAN/PMFBY/SHC snippets
│   ├── data_prep.py                  # KCC cleaning, deduplication & SFT dataset builder
│   ├── build_test_set.py             # Held-out 100-item test set generator
│   ├── contamination_check.py        # Train/test overlap verification
│   ├── prompts.py                    # Shared Task 1 & Task 2 chat prompts
│   ├── eval_metrics.py               # Script-separated metrics (macro-F1, groundedness, abstention)
│   ├── baseline_rules.py             # Baseline 1: regex + RapidFuzz + extractive retrieval
│   └── train_qlora.py                # 4-bit QLoRA fine-tuning on GTX 1650 (4 GB VRAM)
├── scripts/
│   ├── run_data_pipeline.py          # Reproduces cleaning, SFT split & contamination check
│   ├── run_baselines.py              # Evaluates all 3 baselines on test_100.jsonl
│   ├── eval_finetuned.py             # Evaluates QLoRA adapter & merges to FP16
│   └── quantize_and_bench.py         # Converts to GGUF (F16/Q8_0/Q4_K_M) & benchmarks CPU
├── report/
│   ├── report.md                     # <= 4-page technical report + data provenance appendix
│   └── model_card.md                 # 1-page model card
├── demo.py                           # Offline CPU GGUF CLI & interactive demo
└── requirements.txt
```

## Quick Reproduction

### 1. Environment Setup
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

### 2. Data Pipeline & Contamination Check
```bash
PYTHONPATH=. .venv/bin/python scripts/run_data_pipeline.py
```

### 3. Run Baselines
```bash
PYTHONPATH=. .venv/bin/python scripts/run_baselines.py --which all
```

### 4. Fine-Tune with QLoRA, Merge, and Quantise to GGUF
```bash
PYTHONPATH=. .venv/bin/python src/train_qlora.py
PYTHONPATH=. .venv/bin/python scripts/eval_finetuned.py --merge
PYTHONPATH=. .venv/bin/python scripts/quantize_and_bench.py
```

### 5. Run Offline Demo
```bash
PYTHONPATH=. .venv/bin/python demo.py --query "gehu me pila ratua lag gya h kya sprey kre"
PYTHONPATH=. .venv/bin/python demo.py --interactive
```
