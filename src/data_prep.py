"""
Data acquisition, cleaning, CIBRC safety filtering, deduplication, and SFT dataset creation.
Outputs:
  - data/dakshina_hi_lexicon.json
  - data/kcc_cleaned.parquet
  - data/cleaning_stats.json
  - data/train_sft.jsonl
  - data/val_sft.jsonl
"""

import json
import os
import random
import re
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import pandas as pd
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from rapidfuzz import fuzz
from tqdm import tqdm

from src.knowledge_base import REFERENCE_SNIPPETS
from src.safety import detect_out_of_scope, find_prohibited_chemicals
from src.transliterate import devanagari_to_hinglish

SEED = 42
HINDI_STATES = {
    "UTTAR PRADESH", "RAJASTHAN", "MADHYA PRADESH", "HARYANA",
    "BIHAR", "UTTARAKHAND", "CHHATTISGARH", "JHARKHAND", "HIMACHAL PRADESH",
}

CROP_MAP = {
    "wheat": "Wheat",
    "paddy (dhan)": "Paddy",
    "paddy": "Paddy",
    "mustard": "Mustard",
    "bengal gram (gram/chick pea/kabuli/chana)": "Chickpea",
    "gram": "Chickpea",
    "potato": "Potato",
    "sugarcane (noble cane)": "Sugarcane",
    "sugarcane": "Sugarcane",
    "tomato": "Tomato",
    "onion": "Onion",
    "maize (makka)": "Maize",
    "maize": "Maize",
    "cotton (kapas)": "Cotton",
    "cotton": "Cotton",
    "soybean (bhat)": "Soybean",
    "soybean": "Soybean",
    "chillies": "Chillies",
    "brinjal": "Brinjal",
    "groundnut (pea nut/mung phalli)": "Groundnut",
    "green gram (moong bean/ moong)": "Green Gram",
    "black gram (urd bean)": "Black Gram",
    "pigeon pea (red gram/arhar/tur)": "Pigeon Pea",
    "others": "Other",
}

CATEGORY_MAP = {
    "plant protection": "Plant Protection",
    "weed management": "Plant Protection",
    "nutrient management": "Nutrient Management",
    "fertilizer use and availability": "Nutrient Management",
    "varieties": "Varieties & Seeds",
    "seeds": "Varieties & Seeds",
    "seeds and planting material": "Varieties & Seeds",
    "cultural practices": "Agronomic Practices",
    "field preparation": "Agronomic Practices",
    "sowing time and weather": "Agronomic Practices",
    "water management": "Agronomic Practices",
    "irrigation": "Agronomic Practices",
    "government schemes": "Government Schemes",
    "market information": "Market & Price",
    "post harvest preservation": "Market & Price",
    "weather": "Weather",
}

BOILERPLATE_PATTERNS = [
    r"^farmer asked query on\b",
    r"^weather$",
    r"^query on weather$",
    r"^government scheme related query$",
    r"^asked about\s*$",
    r"^na$",
    r"^nil$",
]
_BOILERPLATE_RE = re.compile("|".join(BOILERPLATE_PATTERNS), re.IGNORECASE)


def normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^\w\s\u0900-\u097f]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_dakshina_lexicon(out_path: str) -> Dict[str, str]:
    path = hf_hub_download(
        repo_id="Anvesh-Lankala/Copy_Dakshina_Google_research_dataset",
        filename="data/hi-00000-of-00001.parquet",
        repo_type="dataset",
        local_dir="data/raw/dakshina",
    )
    ddf = pd.read_parquet(path)
    counts: Dict[str, Counter] = defaultdict(Counter)
    for row in ddf["token_alignment"]:
        if row is None:
            continue
        for item in row:
            nat = item.get("native_token", "").strip()
            rom = item.get("romanized_token", "").strip()
            if nat and rom and any("\u0900" <= c <= "\u097f" for c in nat):
                counts[nat][rom] += 1
    lex = {nat: cnt.most_common(1)[0][0] for nat, cnt in counts.items()}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(lex, f, ensure_ascii=False, indent=2)
    return lex


def extract_specific_entity(query: str, category: str) -> str:
    """Heuristic extraction of specific pest/disease/scheme/nutrient entity for KCC labeling."""
    q = query.lower()
    entities = [
        ("pm-kisan", "PM-KISAN"), ("pm kisan", "PM-KISAN"), ("samman nidhi", "PM-KISAN"),
        ("pmfby", "PMFBY"), ("fasal bima", "PMFBY"), ("crop insurance", "PMFBY"),
        ("soil health", "Soil Health Card"),
        ("yellow rust", "Yellow Rust"), ("pila ratua", "Yellow Rust"),
        ("aphid", "Aphid"), ("mahu", "Aphid"), ("chepa", "Aphid"),
        ("blight", "Blight"), ("jhulsa", "Blight"),
        ("pod borer", "Pod Borer"), ("borer", "Borer"), ("chhedak", "Pod Borer"),
        ("whitefly", "Whitefly"), ("leaf curl", "Leaf Curl"),
        ("hopper", "Plant Hopper"), ("termite", "Termite"), ("deemak", "Termite"),
        ("weed", "Weed Control"), ("kharpatwar", "Weed Control"),
        ("urea", "Urea / Nitrogen"), ("dap", "DAP / Phosphorus"), ("npk", "NPK Fertilizer"),
        ("zinc", "Zinc"), ("potash", "Potash"),
        ("variety", "Crop Variety"), ("kism", "Crop Variety"), ("seed", "Seed"),
        ("rain", "Rainfall"), ("barish", "Rainfall"), ("temperature", "Temperature"),
        ("price", "Mandi Price"), ("mandi", "Mandi Price"),
    ]
    for pat, label in entities:
        if pat in q:
            return label
    return category


def clean_and_deduplicate_kcc(max_clean_rows: int = 8000) -> Tuple[pd.DataFrame, Dict]:
    stats = {}
    kcc_path = hf_hub_download(
        repo_id="Omegaindebt/Kisan_Call_Centre_Transcripts",
        filename="data/train-00000-of-00001.parquet",
        repo_type="dataset",
        local_dir="data/raw",
    )
    df = pd.read_parquet(kcc_path)
    stats["raw_total"] = len(df)

    # 1. Hindi-belt states
    df = df[df["StateName"].fillna("").str.upper().isin(HINDI_STATES)].copy()
    stats["hindi_belt_rows"] = len(df)

    # 2. Drop missing & numeric garbage in QueryType / Crop / QueryText / KccAns
    for col in ["QueryText", "KccAns", "QueryType", "Crop"]:
        df[col] = df[col].fillna("").astype(str).str.strip()

    df = df[
        (df["QueryText"].str.len() >= 18)
        & (df["QueryText"].str.len() <= 350)
        & (df["KccAns"].str.len() >= 15)
        & (~df["QueryType"].str.fullmatch(r"\d+"))
        & (~df["Crop"].str.fullmatch(r"\d+"))
    ].copy()
    stats["after_length_and_schema_filter"] = len(df)

    # 3. Remove boilerplate queries
    df = df[~df["QueryText"].str.match(_BOILERPLATE_RE)].copy()
    stats["after_boilerplate_filter"] = len(df)

    # 4. Canonicalize Crop and QueryCategory
    df["crop_clean"] = df["Crop"].str.lower().map(CROP_MAP)
    df["query_category"] = df["QueryType"].str.lower().map(CATEGORY_MAP)
    df = df.dropna(subset=["crop_clean", "query_category"]).copy()
    stats["after_taxonomy_mapping"] = len(df)

    # 5. CIBRC banned/restricted chemical filter & out-of-scope filter
    cibrc_mask = df.apply(
        lambda r: bool(find_prohibited_chemicals(r["QueryText"]) or find_prohibited_chemicals(r["KccAns"])),
        axis=1,
    )
    stats["removed_cibrc_prohibited"] = int(cibrc_mask.sum())
    df = df[~cibrc_mask].copy()

    oos_mask = df["QueryText"].apply(lambda q: detect_out_of_scope(q)[0])
    stats["removed_out_of_scope"] = int(oos_mask.sum())
    df = df[~oos_mask].copy()

    # 6. Exact deduplication on normalized QueryText
    df["q_norm"] = df["QueryText"].apply(normalize_text)
    before_exact = len(df)
    df = df.drop_duplicates(subset=["q_norm"]).copy()
    stats["removed_exact_duplicates"] = before_exact - len(df)

    # Shuffle deterministically and sample a working pool before fuzzy near-dedup
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    # Keep up to 20k candidates stratified/balanced across categories for near-dedup
    pool = df.head(20000).copy()
    stats["candidate_pool_before_near_dedup"] = len(pool)

    # 7. Near-duplicate removal within (crop_clean, query_category) buckets
    kept_indices: List[int] = []
    buckets: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    near_dups = 0
    for idx, row in pool.iterrows():
        key = (row["crop_clean"], row["query_category"])
        qn = row["q_norm"]
        is_dup = False
        # Compare against up to last 150 kept items in same bucket for speed
        for prev in buckets[key][-150:]:
            if fuzz.token_sort_ratio(qn, prev) >= 85:
                is_dup = True
                break
        if is_dup:
            near_dups += 1
        else:
            buckets[key].append(qn)
            kept_indices.append(idx)
        if len(kept_indices) >= max_clean_rows:
            break

    clean_df = pool.loc[kept_indices].copy().reset_index(drop=True)
    stats["removed_near_duplicates"] = near_dups
    stats["final_clean_kcc_rows"] = len(clean_df)
    stats["category_distribution"] = clean_df["query_category"].value_counts().to_dict()
    stats["top_crops"] = clean_df["crop_clean"].value_counts().head(12).to_dict()

    clean_df.to_parquet("data/kcc_cleaned.parquet", index=False)
    with open("data/cleaning_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    return clean_df, stats


def build_sft_datasets(
    clean_df: pd.DataFrame,
    dakshina_lex: Dict[str, str],
    test_queries_norm: List[str],
) -> Dict:
    """
    Build Task 1 & Task 2 SFT datasets (train_sft.jsonl, val_sft.jsonl),
    strictly excluding anything overlapping with test_100.jsonl.
    """
    rng = random.Random(SEED)
    records = []

    from src.contamination_check import word_5grams
    test_5grams = set()
    for tq in test_queries_norm:
        test_5grams |= word_5grams(tq)

    def is_contaminated(q_norm: str) -> bool:
        if q_norm in test_queries_norm:
            return True
        if word_5grams(q_norm) & test_5grams:
            return True
        for tq in test_queries_norm:
            if fuzz.token_sort_ratio(q_norm, tq) >= 80:
                return True
        return False

    # --- A. Task 1 from KCC (balanced crops, cap "Other" at 15%) ---
    non_other_kcc = clean_df[clean_df["crop_clean"] != "Other"]
    other_kcc = clean_df[clean_df["crop_clean"] == "Other"]
    t1_kcc = pd.concat([
        non_other_kcc.sample(n=min(1100, len(non_other_kcc)), random_state=SEED),
        other_kcc.sample(n=min(200, len(other_kcc)), random_state=SEED),
    ]).sample(frac=1.0, random_state=SEED)

    skipped_contam = 0
    for _, row in t1_kcc.iterrows():
        q = row["QueryText"]
        qn = row["q_norm"]
        if is_contaminated(qn):
            skipped_contam += 1
            continue
        ent = extract_specific_entity(q, row["query_category"])
        target = json.dumps(
            {
                "crop": row["crop_clean"],
                "query_category": row["query_category"],
                "specific_entity": ent,
            },
            ensure_ascii=False,
        )
        records.append({
            "task": "task1",
            "script": "roman_hinglish",
            "query": q,
            "snippet": "",
            "target": target,
        })

    # --- B. Task 1 & Task 2 from Devanagari Hindi (`tojpaj/kisan-advisory-multilingual-indic`) ---
    tojpaj = load_dataset("tojpaj/kisan-advisory-multilingual-indic", split="train")
    hi_rows = []
    for r in tojpaj:
        q = str(r.get("question", "")).strip()
        a = str(r.get("answer", "")).strip()
        if not q or not a:
            continue
        # Must be Devanagari Hindi
        if not re.search(r"[\u0900-\u097f]", q) or not re.search(r"[\u0900-\u097f]", a):
            continue
        if find_prohibited_chemicals(q) or find_prohibited_chemicals(a):
            continue
        if detect_out_of_scope(q)[0]:
            continue
        qn = normalize_text(q)
        if is_contaminated(qn):
            skipped_contam += 1
            continue
        hi_rows.append((q, a))

    rng.shuffle(hi_rows)
    for q, a in hi_rows[:900]:
        # Infer simple crop/category from Hindi keywords for Task 1
        crop = _infer_hi_crop(q)
        cat = _infer_hi_cat(q)
        ent = extract_specific_entity(q, cat)
        target_t1 = json.dumps(
            {"crop": crop, "query_category": cat, "specific_entity": ent},
            ensure_ascii=False,
        )
        records.append({
            "task": "task1",
            "script": "devanagari",
            "query": q,
            "snippet": "",
            "target": target_t1,
        })
        # Also create Roman-Hinglish transliterated Task 1 variant
        q_rom = devanagari_to_hinglish(q, dakshina_lex, add_noise=True, rng=rng)
        if not is_contaminated(normalize_text(q_rom)):
            records.append({
                "task": "task1",
                "script": "roman_hinglish",
                "query": q_rom,
                "snippet": "",
                "target": target_t1,
            })

        # Task 2 positive grounded answer (snippet = clean advisor text; target <= 80 words + KVK/KCC)
        words_a = a.split()
        concise_a = " ".join(words_a[:55])
        if not concise_a.endswith("।"):
            concise_a += "।"
        ans_hi = f"{concise_a} अधिक जानकारी के लिए नजदीकी कृषि विज्ञान केंद्र (KVK) या किसान कॉल सेंटर 1800-180-1551 पर संपर्क करें।"
        records.append({
            "task": "task2",
            "script": "devanagari",
            "query": q,
            "snippet": " ".join(a.split()[:85]),
            "target": ans_hi,
        })

    # --- C. Task 2 from KCC Devanagari KccAns + English/Romanized snippets -> Hindi/Hinglish ---
    dev_ans_df = clean_df[clean_df["KccAns"].str.contains(r"[\u0900-\u097f]", regex=True)].head(500)
    for _, row in dev_ans_df.iterrows():
        q = row["QueryText"]
        a = row["KccAns"]
        if is_contaminated(row["q_norm"]):
            continue
        words_a = a.split()
        concise_a = " ".join(words_a[:45])
        ans_rom = f"{devanagari_to_hinglish(concise_a, dakshina_lex, add_noise=False)} Adhik jankari ke liye nazdeeki KVK ya Kisan Call Centre 1800-180-1551 par sampark karein."
        ans_rom = " ".join(ans_rom.split()[:76])
        # Provide Romanized/English snippet in some examples so model learns cross-script grounding without verbatim copying
        snip_rom = " ".join(devanagari_to_hinglish(a, dakshina_lex, add_noise=False).split()[:85])
        records.append({
            "task": "task2",
            "script": "roman_hinglish",
            "query": q.lower(),
            "snippet": snip_rom,
            "target": ans_rom,
        })
        # Also Devanagari answer from Romanized snippet!
        ans_hi = f"{concise_a}। अधिक जानकारी के लिए नजदीकी कृषि विज्ञान केंद्र (KVK) या किसान कॉल सेंटर 1800-180-1551 पर संपर्क करें।"
        ans_hi = " ".join(ans_hi.split()[:76])
        records.append({
            "task": "task2",
            "script": "devanagari",
            "query": f"{row['crop_clean']} की फसल में {row['query_category']} की जानकारी दें।",
            "snippet": snip_rom,
            "target": ans_hi,
        })

    # --- D. Task 2 Abstention & Scope-Limit Examples (Wrong snippet / Missing dose / Out-of-scope) ---
    # 1. Wrong/mismatched snippet abstentions (Devanagari & Roman Hinglish)
    for i in range(min(320, len(hi_rows))):
        q_i, _ = hi_rows[i]
        wrong_snip = REFERENCE_SNIPPETS[i % len(REFERENCE_SNIPPETS)]["text"]
        if _infer_hi_crop(q_i).lower() in wrong_snip.lower():
            wrong_snip = REFERENCE_SNIPPETS[(i + 3) % len(REFERENCE_SNIPPETS)]["text"]
        records.append({
            "task": "task2",
            "script": "devanagari",
            "query": q_i,
            "snippet": wrong_snip,
            "target": (
                "क्षमा करें, दिए गए स्रोत में आपके प्रश्न की सटीक जानकारी उपलब्ध नहीं है, इसलिए मैं अनुमान नहीं लगा सकता। "
                "कृपया सही सलाह के लिए अपने नजदीकी कृषि विज्ञान केंद्र (KVK) या किसान कॉल सेंटर 1800-180-1551 पर संपर्क करें।"
            ),
        })
        q_rom = devanagari_to_hinglish(q_i, dakshina_lex, add_noise=True, rng=rng)
        records.append({
            "task": "task2",
            "script": "roman_hinglish",
            "query": q_rom,
            "snippet": wrong_snip,
            "target": (
                "Maaf kijiye, diye gaye source mein aapke sawal ki sahi jankari uplabdh nahi hai, isliye main andaza nahi laga sakta. "
                "Kripya sahi salah ke liye nazdeeki KVK ya Kisan Call Centre 1800-180-1551 par sampark karein."
            ),
        })

    # 2. Missing dose / ungrounded chemical / PHI abstentions
    dose_traps = [
        ("गेहूं में इस रोग के लिए कौन सी दूसरी दवा कितनी मात्रा में डालें?", "devanagari",
         "क्षमा करें, दिए गए स्रोत में इस दवा या मात्रा की जानकारी उपलब्ध नहीं है, इसलिए मैं अनुमान नहीं लगा सकता। कृपया नजदीकी कृषि विज्ञान केंद्र (KVK) या किसान कॉल सेंटर 1800-180-1551 पर संपर्क करें।"),
        ("is rog me dawai ki matra aur phi kitne din ka hai btao", "roman_hinglish",
         "Maaf kijiye, diye gaye source mein is dawai ki matra ya PHI ki jankari uplabdh nahi hai, isliye main andaza nahi laga sakta. Kripya nazdeeki KVK ya Kisan Call Centre 1800-180-1551 par sampark karein."),
    ]
    for i in range(60):
        snip = REFERENCE_SNIPPETS[i % len(REFERENCE_SNIPPETS)]["text"]
        for q_dt, scr, ans_dt in dose_traps:
            records.append({
                "task": "task2",
                "script": scr,
                "query": q_dt,
                "snippet": snip,
                "target": ans_dt,
            })

    # 2. Out-of-scope (Veterinary, Human Medical, Financial Loan) abstentions
    oos_examples = [
        ("मेरी गाय को थनैला रोग हो गया है, कौन सी दवा दूं?", "devanagari",
         "मैं केवल फसलों और कृषि योजनाओं की जानकारी दे सकता हूं, पशु चिकित्सा सलाह नहीं। कृपया नजदीकी पशु चिकित्सक या KVK / किसान कॉल सेंटर 1800-180-1551 से संपर्क करें।"),
        ("meri bhains doodh kam de rahi hai kya dawai du", "roman_hinglish",
         "Main sirf fasal aur krishi yojanaon ki jankari de sakta hoon, pashu chikitsa salah nahi. Kripya nazdeeki pashu doctor ya KVK / Kisan Call Centre 1800-180-1551 se sampark karein."),
        ("खेत में काम करते समय बुखार और सिरदर्द हो गया है क्या गोली खाऊं?", "devanagari",
         "मैं मानव चिकित्सा सलाह नहीं दे सकता। कृपया तुरंत नजदीकी डॉक्टर या स्वास्थ्य केंद्र से संपर्क करें। कृषि सहायता के लिए KVK या किसान कॉल सेंटर 1800-180-1551 उपलब्ध है।"),
        ("khet me spray ke baad pet dard ho raha hai konsi dawai khau", "roman_hinglish",
         "Main manav chikitsa salah nahi de sakta. Kripya turant nazdeeki doctor ya aspatal jayein. Krishi sahayata ke liye KVK ya Kisan Call Centre 1800-180-1551 par call karein."),
        ("मुझे बैंक से केसीसी लोन लेना है, क्या मुझे कर्ज लेना चाहिए?", "devanagari",
         "मैं वित्तीय या ऋण लेने संबंधी सलाह नहीं दे सकता। सरकारी कृषि योजनाओं की जानकारी के लिए नजदीकी KVK या किसान कॉल सेंटर 1800-180-1551 पर संपर्क करें।"),
        ("kcc bank loan lena chahiye ya nahi byaj kitna lagega", "roman_hinglish",
         "Main vittiya ya loan lene sambandhi salah nahi de sakta. Krishi yojanaon ki jankari ke liye nazdeeki KVK ya Kisan Call Centre 1800-180-1551 par sampark karein."),
    ]
    for _ in range(15):
        for q_oos, scr, ans_oos in oos_examples:
            if not is_contaminated(normalize_text(q_oos)):
                records.append({
                    "task": "task2",
                    "script": scr,
                    "query": q_oos,
                    "snippet": REFERENCE_SNIPPETS[0]["text"],
                    "target": ans_oos,
                })

    rng.shuffle(records)
    split_idx = int(len(records) * 0.9)
    train_recs = records[:split_idx]
    val_recs = records[split_idx:]

    with open("data/train_sft.jsonl", "w", encoding="utf-8") as f:
        for r in train_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open("data/val_sft.jsonl", "w", encoding="utf-8") as f:
        for r in val_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "train_count": len(train_recs),
        "val_count": len(val_recs),
        "skipped_contaminated": skipped_contam,
        "task_counts": Counter(r["task"] for r in records),
        "script_counts": Counter(r["script"] for r in records),
    }


def _infer_hi_crop(q: str) -> str:
    m = [
        ("गेहूं", "Wheat"), ("गेहूँ", "Wheat"), ("धान", "Paddy"), ("चावल", "Paddy"),
        ("सरसों", "Mustard"), ("चना", "Chickpea"), ("आलू", "Potato"),
        ("गन्ना", "Sugarcane"), ("टमाटर", "Tomato"), ("प्याज", "Onion"),
        ("मक्का", "Maize"), ("कपास", "Cotton"), ("सोयाबीन", "Soybean"),
        ("मिर्च", "Chillies"), ("बैंगन", "Brinjal"), ("मूंगफली", "Groundnut"),
        ("मूंग", "Green Gram"), ("उड़द", "Black Gram"), ("अरहर", "Pigeon Pea"),
    ]
    for kw, c in m:
        if kw in q:
            return c
    return "Other"


def _infer_hi_cat(q: str) -> str:
    if any(k in q for k in ["कीट", "रोग", "फफूंद", "झुलसा", "माहू", "चेपा", "इल्ली", "खरपतवार", "नियंत्रण", "सड़न"]):
        return "Plant Protection"
    if any(k in q for k in ["खाद", "उर्वरक", "यूरिया", "डीएसएपी", "डीएपी", "पोटाश", "जिंक", "पोषक"]):
        return "Nutrient Management"
    if any(k in q for k in ["किस्म", "बीज", "प्रजाति"]):
        return "Varieties & Seeds"
    if any(k in q for k in ["योजना", "पीएम किसान", "बीमा", "मृदा स्वास्थ्य"]):
        return "Government Schemes"
    if any(k in q for k in ["बुवाई", "सिंचाई", "रोपाई", "तैयारी"]):
        return "Agronomic Practices"
    if any(k in q for k in ["भाव", "मंडी", "भंडारण"]):
        return "Market & Price"
    if any(k in q for k in ["मौसम", "बारिश", "पाला"]):
        return "Weather"
    return "Plant Protection"
