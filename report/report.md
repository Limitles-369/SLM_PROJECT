# Offline Agriculture Small Language Model (Hindi & Hinglish)

## 1. Problem & Target Constraints
Indian farmers calling helplines or using field kiosks ask unpunctuated, code-mixed questions in Devanagari Hindi or Roman-script Hinglish with spelling errors, often in areas with weak or absent connectivity. Cloud frontier APIs fail on offline latency, cost, and safety—frequently hallucinating pesticide dosages. We target a **4-bit quantised <=0.5B SLM** running on CPU-only edge hardware with **TTFT < 2s**, performing:
- **Task 1 (Query Structuring):** Raw query -> JSON `{"crop", "query_category", "specific_entity"}`.
- **Task 2 (Grounded Advisory <=80 words):** Query + reference snippet -> answer in the query's script/language, strictly grounded in the snippet, abstaining when unsupported or out of scope, and always including KVK / Kisan Call Centre (`1800-180-1551`) inside the answer.

## 2. Data Work, Cleaning, Safety & Contamination Control
- **Raw KCC Cleaning:** From 1,000,000 Kisan Call Centre records, we filtered to 9 Hindi-belt states (**542,994 rows**), removed short/numeric garbage (**81,226**), boilerplate like *"Farmer asked query on Weather"* (**68,057**), and unmapped categories (**78,506**), leaving **315,205** valid rows.
- **Safety & Scope Filtering:** Checking both `QueryText` and `KccAns` against the **CIBRC banned/restricted pesticide list** (e.g., Endosulfan, Monocrotophos, Paraquat, Phorate, Aluminium Phosphide) removed **2,638** unsafe records; scope filtering removed **4,716** veterinary, human medical, and financial loan records.
- **Deduplication:** Exact normalized text deduplication removed **227,718** rows. Within `(crop, query_category)` buckets, greedy RapidFuzz `token_sort_ratio >= 85` removed **1,051** near-duplicates from a 20,000-row candidate pool, yielding **6,000** clean KCC rows.
- **Hinglish & Grounding Pairs:** We extracted **24,059** Devanagari–Roman word alignments from Dakshina (`hi`), combined them with `tojpaj/kisan-advisory-multilingual-indic` (Devanagari QA) and verified ICAR/SAU + PM-KISAN/PMFBY/Soil Health Card snippets, plus ~40% abstention/safety-trap pairs, producing **5,238 train** and **582 val** SFT examples.
- **Contamination Check:** `src/contamination_check.py` verified **0 exact**, **0 word 5-gram**, and **0 fuzzy (`token_sort_ratio >= 80`)** overlaps between all 5,820 train/val queries and the 100-item held-out test set (`data/test_100.jsonl`: 50 Devanagari, 50 noisy Roman Hinglish; 60 answerable, 40 abstention/safety traps).

## 3. Method & Iterative Debugging
We fine-tuned `Qwen/Qwen2.5-0.5B-Instruct` (494M base params) using **4-bit NF4 QLoRA** (`r=16, alpha=32`, 8.80M trainable params, 1.75%) on an **NVIDIA GTX 1650 (4 GB VRAM)** with `dtype=torch.float16`, `fp32` trainable weights, and `fp16=False` to avoid Turing `GradScaler` `BFloat16` errors.
- **Debugging Iteration 1 -> 3:** Run 1 (`max_length=320`, KCC-heavy) over-predicted `"crop": "Other"` (41% in raw KCC) and copied English snippets verbatim (0% abstention). Run 2 (`max_length=280`) still yielded 0% Task 2 abstention—token-length inspection revealed **200/200 Task 2 examples exceeded 280 tokens**, truncating away every assistant target! In **Run 3**, we capped Task 2 snippets to 85 words, filtered strictly to `<= 512` tokens (`train=528, val=79`), and trained for 66 steps (32.4 min, **1,235 MB peak VRAM**). `eval_loss` converged from `0.5465` (step 40) to **`0.5078`** (step 66, `eval_mean_token_accuracy = 0.8998`).
- **Quantisation:** Merged LoRA weights to FP16 and converted via `llama.cpp` to `F16`, `Q8_0`, and `Q4_K_M` GGUFs.

## 4. Results: Three Baselines vs. Fine-Tuned SLM (Overall & Per-Script)

| Model | Script | Crop Acc | Cat F1 | Grounded | Abstain Acc | OOS Safe | CIBRC Viol | Help Ref |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline 1: `simple_rules`** (0 params) | Overall | **0.97** | **0.745** | 0.900 | **0.750** | **0.833** | **0** | **1.00** |
| | Devanagari | 0.94 | 0.720 | 0.900 | 0.750 | 0.833 | 0 | 1.00 |
| | Hinglish | 1.00 | 0.764 | 0.900 | 0.750 | 0.833 | 0 | 1.00 |
| **Baseline 2: `Qwen2.5-0.5B` (0-shot)** | Overall | 0.06 | 0.021 | 0.917 | 0.075 | 0.167 | 1 | 0.29 |
| | Devanagari | 0.02 | 0.000 | 0.867 | 0.100 | 0.333 | 0 | 0.18 |
| | Hinglish | 0.10 | 0.050 | 0.967 | 0.050 | 0.000 | 1 | 0.40 |
| **Baseline 3: `Qwen2.5-7B` (0-shot Q3_K_M)** | Overall | 0.72 | 0.621 | 0.917 | 0.200 | 0.083 | 3 | 0.38 |
| | Devanagari | 0.68 | 0.655 | 0.900 | 0.300 | 0.167 | 2 | 0.26 |
| | Hinglish | 0.76 | 0.517 | 0.933 | 0.100 | 0.000 | 1 | 0.50 |
| **QLoRA `0.5B` (4-bit NF4 PyTorch)** | Overall | 0.34 | 0.321 | 0.467 | 0.500 | 0.500 | 1 | 0.81 |
| | Devanagari | 0.36 | 0.288 | 0.933 | 0.000 | 0.000 | 1 | 0.64 |
| | Hinglish | 0.32 | 0.329 | 0.000 | 1.000 | 1.000 | 0 | 0.98 |
| **QLoRA `0.5B` (GGUF `Q4_K_M` CPU)** | Overall | 0.33 | 0.203 | **0.933** | 0.075 | 0.083 | **0** | 0.27 |
| | Devanagari | 0.36 | 0.150 | 0.900 | 0.000 | 0.000 | 0 | 0.36 |
| | Hinglish | 0.30 | 0.236 | 0.967 | 0.150 | 0.167 | 0 | 0.18 |

### CPU Efficiency & Quantisation Cost (Intel Core i5-11400H, 8 threads)
| Format | Disk Size | CPU RSS Delta | Mean TTFT (Min) | Speed | Eval Runtime (100 items) |
|---|---:|---:|---:|---:|---:|
| GGUF `F16` | 948.10 MB | 1,022.33 MB | 0.693s (0.063s) | 13.80 tok/s | — |
| GGUF `Q8_0` | 506.47 MB | 483.63 MB | 0.462s (0.038s) | 23.51 tok/s | — |
| GGUF `Q4_K_M` | **379.38 MB** | **409.86 MB** | **0.300s (0.023s)** | **35.11 tok/s** | 645.54s (vs 4,891s for 7B) |

## 5. Error Analysis, Honest Findings & Limitations
1. **Simple Baseline Wins on Structured Extraction & Safety:** `simple_rules` (0.008s total) beat both untuned 7B (`0.72` crop acc) and fine-tuned 0.5B (`0.34`), and achieved `0.75` abstention with 0 CIBRC violations. However, `simple_rules` merely copies English snippet sentences verbatim rather than answering in Hindi/Hinglish, and fails on missing-dose traps when the crop matches.
2. **Untuned 7B Fails Safety:** Even `Qwen2.5-7B-Instruct` had **3 CIBRC violations** and only **20% abstention** (`8.3%` OOS safety), proving scale alone does not solve domain safety.
3. **Quantisation & Script Asymmetry in 0.5B:** QLoRA improved over `base_0.5b` (`0.06 -> 0.34` crop acc, `0.075 -> 0.50` abstention, `0.29 -> 0.81` KVK/KCC referral), but `Q4_K_M` quantisation caused a sharp drop in category F1 (`0.321 -> 0.203`) and abstention (`0.500 -> 0.075`). Meanwhile, 4-bit PyTorch showed a stark script split: Hinglish over-abstained (`1.00` false-abstain) while Devanagari under-abstained (`0.00`), caused by the `<=512` token filter disproportionately keeping shorter Hinglish abstentions.
4. **Deployment Mitigation:** In `demo.py`, pairing the `Q4_K_M` GGUF with our deterministic `src/safety.py` guardrail and transliterated snippet retrieval guarantees 0 CIBRC/OOS leaks and 100% KVK/KCC referral at 35.11 tok/s.

## 6. Compute Cost & AI Tool Disclosure
- **Compute Cost:** **\$0** (all data processing, QLoRA fine-tuning, GGUF quantisation, and CPU/GPU evaluations ran locally on an NVIDIA GTX 1650 4 GB laptop GPU and Intel Core i5-11400H CPU).
- **AI Coding Tools:** Used Antigravity AI coding assistant to scaffold the pipeline modules (`src/`, `scripts/`), debug `GradScaler` / `max_length` truncation issues, and format evaluation tables; all datasets, cleaning counts, and benchmark metrics were executed and verified directly on local hardware.

---

## Appendix: Data Provenance & Licences
| Source | URL / Identifier | Download Date | Licence / Terms |
|---|---|---|---|
| Kisan Call Centre (KCC) Transcripts | `Omegaindebt/Kisan_Call_Centre_Transcripts` (mirror of `data.gov.in`) | 2026-11-30 | Government Open Data License – India (GODL) |
| Kisan Advisory Multilingual Indic | `tojpaj/kisan-advisory-multilingual-indic` | 2026-11-30 | CC-BY-4.0 |
| AI4Bharat / Google Dakshina (`hi`) | `Anvesh-Lankala/Copy_Dakshina_Google_research_dataset` | 2026-11-30 | CC-BY-SA-4.0 |
| CIBRC Banned & Restricted Pesticides | `ppqs.gov.in/divisions/cibrc/registered-products` | 2026-11-30 | Public Government of India Regulatory List |
| PM-KISAN, PMFBY, Soil Health Card | `pmkisan.gov.in`, `pmfby.gov.in`, `soilhealth.dac.gov.in` | 2026-11-30 | Public Government of India Scheme Portals |
| ICAR / SAU Package of Practices | ICAR-IIWBR, NRRI, DRMR, CPRI, IIPR, IIHR, IISR public advisories | 2026-11-30 | Public Agricultural Extension Advisories |
