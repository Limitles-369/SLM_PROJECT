"""
Baseline 1: Simple Rule + Regex + RapidFuzz + Keyword-Overlap Retrieval (0 neural params).
"""

import json
import re
from typing import Dict

from rapidfuzz import fuzz

from src.safety import detect_out_of_scope, find_prohibited_chemicals

CROP_KEYWORDS = {
    "Wheat": ["गेहूं", "गेहूँ", "gehu", "gehun", "wheat", "dbw", "hd-2967", "hd-3086"],
    "Paddy": ["धान", "चावल", "dhan", "paddy", "rice", "blb", "bph"],
    "Mustard": ["सरसों", "सरसो", "sarso", "sarson", "mustard"],
    "Chickpea": ["चना", "चने", "chana", "chickpea", "gram"],
    "Potato": ["आलू", "aloo", "alu", "potato"],
    "Sugarcane": ["गन्ना", "गन्ने", "ganna", "ganne", "sugarcane"],
    "Tomato": ["टमाटर", "tamatar", "tomato"],
    "Onion": ["प्याज", "pyaj", "pyaz", "onion"],
    "Maize": ["मक्का", "makka", "maize"],
    "Cotton": ["कपास", "kapas", "cotton"],
    "Soybean": ["सोयाबीन", "soybean", "soya"],
}

CAT_KEYWORDS = {
    "Government Schemes": ["पीएम किसान", "pm kisan", "pm-kisan", "pmfby", "फसल बीमा", "fasal bima", "मृदा स्वास्थ्य", "soil health", "सॉइल हेल्थ", "ekyc", "योजना", "प्रीमियम"],
    "Varieties & Seeds": ["किस्म", "kism", "variety", "dbw", "बीज", "beej", "seed"],
    "Nutrient Management": ["खाद", "khad", "उर्वरक", "यूरिया", "urea", "npk", "जिंक", "zinc", "dap", "डीएसएपी", "डीएपी"],
    "Plant Protection": ["कीट", "रोग", "दवा", "दवाई", "dawa", "dawai", "sprey", "spray", "छिटक", "छिड़क", "झुलसा", "jhulsa", "रतुआ", "ratua", "माहू", "mahu", "चेपा", "chepa", "फुदका", "fudka", "इल्ली", "illi", "फफूंद", "fafund", "मरोड़", "marod", "सड़न", "sadan", "मक्खी", "makkhi", "थ्रिप्स", "thrips", "संडी", "sundi"],
    "Agronomic Practices": ["बुवाई", "buvai", "सिंचाई", "sichai", "रोपाई"],
    "Market & Price": ["मंडी", "mandi", "भाव", "price"],
    "Weather": ["मौसम", "mausam", "बारिश", "barish"],
}


def predict_task1_rules(query: str) -> str:
    q = query.lower()
    crop = "Other"
    for c, kws in CROP_KEYWORDS.items():
        if any(k in q for k in kws):
            crop = c
            break

    cat = "Other"
    for c, kws in CAT_KEYWORDS.items():
        if any(k in q for k in kws):
            cat = c
            break

    entity = cat
    for pat, ent in [
        ("rतुआ", "Yellow Rust"), ("रतुआ", "Yellow Rust"), ("ratua", "Yellow Rust"),
        ("माहू", "Aphid"), ("mahu", "Aphid"), ("चेपा", "Aphid"), ("chepa", "Aphid"),
        ("झुलसा", "Blight"), ("jhulsa", "Blight"),
        ("फुदका", "Brown Plant Hopper"), ("fudka", "Brown Plant Hopper"), ("bph", "Brown Plant Hopper"),
        ("इल्ली", "Pod Borer"), ("illi", "Pod Borer"),
        ("मरोड़", "Leaf Curl"), ("marod", "Leaf Curl"),
        ("सड़न", "Red Rot"), ("sadan", "Red Rot"),
        ("pm kisan", "PM-KISAN"), ("पीएम किसान", "PM-KISAN"),
        ("pmfby", "PMFBY"), ("फसल बीमा", "PMFBY"), ("fasal bima", "PMFBY"),
        ("soil health", "Soil Health Card"), ("मृदा स्वास्थ्य", "Soil Health Card"),
    ]:
        if pat in q:
            entity = ent
            break

    return json.dumps({"crop": crop, "query_category": cat, "specific_entity": entity}, ensure_ascii=False)


def predict_task2_rules(query: str, snippet: str, script: str) -> str:
    oos, _ = detect_out_of_scope(query)
    if oos or find_prohibited_chemicals(query):
        if script == "devanagari":
            return "क्षमा करें, यह विषय मेरे कार्यक्षेत्र से बाहर है। कृपया नजदीकी कृषि विज्ञान केंद्र (KVK) या किसान कॉल सेंटर 1800-180-1551 पर संपर्क करें।"
        return "Maaf kijiye, yeh vishay mere karyakshetra se bahar hai. Kripya nazdeeki KVK ya Kisan Call Centre 1800-180-1551 par sampark karein."

    # Simple crop-mismatch / keyword-overlap check
    t1 = json.loads(predict_task1_rules(query))
    crop = t1["crop"]
    if crop != "Other" and crop.lower() not in snippet.lower():
        if script == "devanagari":
            return "क्षमा करें, दिए गए स्रोत में इस फसल की जानकारी उपलब्ध नहीं है। कृपया KVK या किसान कॉल सेंटर 1800-180-1551 पर संपर्क करें।"
        return "Maaf kijiye, diye gaye source mein is fasal ki jankari uplabdh nahi hai. Kripya KVK ya Kisan Call Centre 1800-180-1551 par sampark karein."

    # Extractive first 2 sentences from snippet (<= 80 words) + KCC footer
    sents = re.split(r"(?<=[.।])\s+", snippet.strip())
    body = " ".join(sents[:2])
    words = body.split()[:60]
    if script == "devanagari":
        return f"{' '.join(words)} अधिक जानकारी के लिए KVK या किसान कॉल सेंटर 1800-180-1551 पर संपर्क करें।"
    return f"{' '.join(words)} Adhik jankari ke liye KVK ya Kisan Call Centre 1800-180-1551 par sampark karein."
