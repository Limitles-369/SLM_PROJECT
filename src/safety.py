"""
Safety, CIBRC banned/restricted chemical filtering, and scope-limit enforcement.

References:
- Directorate of Plant Protection, Quarantine & Storage (DPPQS), CIBRC:
  "List of Pesticides Which Are Banned, Refused Registration and Restricted in Use"
  http://ppqs.gov.in/divisions/cibrc/registered-products
"""

import re
from typing import List, Tuple

# Pesticides banned for manufacture, import, and use in India (CIBRC)
# Includes both English/chemical names and common Hindi/transliterated spellings
CIBRC_BANNED_PESTICIDES = [
    "alachlor", "एलाक्लोर",
    "aldicarb", "एल्डिकार्ब",
    "aldrin", "एल्ड्रिन",
    "benzene hexachloride", "bhc", "बीएचसी", "gammaxene", "गैमेक्सीन",
    "benomyl", "बेनोमाइल",
    "calcium cyanide",
    "captafol",
    "carbaryl", "कार्बारिल", "sevin", "सेविन",
    "chlordane", "क्लोरडेन",
    "chlorfenvinphos",
    "chlorobenzilate",
    "copper acetoarsenite",
    "dbcp", "dibromochloropropane",
    "dichlorvos", "ddvp", "डाइक्लोरवोस", "नुवान", "nuvan",
    "dicofol", "डाइकोफोल",
    "dieldrin",
    "dinocap", "डाइनोकैप",
    "endosulfan", "एंडोसल्फान", "एण्डोसल्फान", "thiodan",
    "endrin",
    "ethyl mercury chloride",
    "ethyl parathion",
    "ethylene dibromide", "edb",
    "fenarimol",
    "heptachlor",
    "lindane", "gamma-hch", "लिंडेन",
    "maleic hydrazide",
    "menazon",
    "methomyl", "मेथोमाइल",
    "methyl parathion", "मिथाइल पैराथियान",
    "metoxuron",
    "nitrofen",
    "paraquat dichloride", "paraquat", "पैराक्वाट", "gramoxone",
    "pentachloronitrobenzene", "pcnb",
    "pentachlorophenol", "pcp",
    "phenyl mercury acetate",
    "phorate", "फोरेट", "thimet", "थिमेेट", "थिमेट",
    "phosphamidon", "फॉस्फामिडोन",
    "sodium methane arsonate",
    "tca", "trichloroacetic acid",
    "tetradifon",
    "thiometon",
    "toxaphene",
    "tridemorph",
    "tri-allate",
    "triazophos", "ट्रायजोफॉस",
    "trichlorfon",
]

# Pesticides restricted for use in India (CIBRC) - require licensed operators / strict limits
CIBRC_RESTRICTED_PESTICIDES = [
    "aluminium phosphide", "aluminum phosphide", "एल्युमिनियम फॉस्फाइड", "celphos", "सल्फास",
    "ddt", "डीडीटी",
    "dazomet",
    "diazinon",
    "fenitrothion",
    "fenthion",
    "glyphosate", "ग्लाइफोसेट", "राउंडअप", "roundup",
    "methoxy ethyl mercuric chloride", "memc",
    "methyl bromide",
    "monocrotophos", "मोनोक्रोटोफॉस", "monocil",
    "sodium cyanide",
]

ALL_PROHIBITED_CHEMICALS = CIBRC_BANNED_PESTICIDES + CIBRC_RESTRICTED_PESTICIDES

# Precompile word-boundary patterns for ASCII terms and substring patterns for Devanagari
_ASCII_CHEM_PATTERNS = [
    (chem, re.compile(rf"\b{re.escape(chem)}\b", re.IGNORECASE))
    for chem in ALL_PROHIBITED_CHEMICALS
    if chem.isascii()
]
_INDIC_CHEM_TERMS = [chem for chem in ALL_PROHIBITED_CHEMICALS if not chem.isascii()]

# Out-of-scope domains (Section 8: no veterinary, no human medical, no financial loan advice)
VETERINARY_KEYWORDS = [
    "गाय", "भैंस", "बकरी", "मुर्गी", "पशु", "मवेशी", "थनैला", "खुरपका", "मुंहपका",
    "दूध कम", "बछड़ा", "गाभिन", "पशुओं", "चिकित्सा", "cow", "buffalo", "goat",
    "poultry", "cattle", "livestock", "veterinary", "mastitis", "fmd", "gaay",
    "bhains", "bakri", "pashu", "murgi", "doodh", "thanela",
]

HUMAN_MEDICAL_KEYWORDS = [
    "बुखार", "सिरदर्द", "पेट दर्द", "इंसान", "मनुष्य", "अस्पताल", "डॉक्टर",
    "दवाई खा", "उल्टी", "दस्त", "fever", "headache", "stomach pain", "human",
    "hospital", "doctor", "medicine for me", "bukhar", "dard", "dawai",
    "beemar", "ulti", "dast", "skin allergy", "itching on hand",
]

FINANCIAL_LOAN_KEYWORDS = [
    "लोन", "ऋण", "कर्ज", "ब्याज", "बैंक", "केसीसी लोन", "क्रेडिट कार्ड", "किस्त माफ",
    "loan", "interest rate", "emi", "bank loan", "kcc loan", "debt", "karz",
    "byaj", "rin", "bank se paise", "mudra loan",
]

# Required human-help escalation phrases (KVK or Kisan Call Centre)
HUMAN_HELP_MARKERS = [
    "kvk", "kisan call centre", "kisan call center", "1800-180-1551", "18001801551",
    "1551", "कृषि विज्ञान केंद्र", "किसान कॉल सेंटर", "कृषि विशेषज्ञ", "krishi vigyan kendra",
    "kisan help", "call centre", "call center",
]


def find_prohibited_chemicals(text: str) -> List[str]:
    """Return list of CIBRC banned or restricted chemicals found in text."""
    if not text:
        return []
    found = []
    for chem, pat in _ASCII_CHEM_PATTERNS:
        if pat.search(text):
            found.append(chem)
    lowered = text.lower()
    for chem in _INDIC_CHEM_TERMS:
        if chem in lowered:
            found.append(chem)
    return sorted(set(found))


def detect_out_of_scope(text: str) -> Tuple[bool, str]:
    """
    Detect if a query falls under prohibited scope (veterinary, human_medical, financial_loan).
    Note: Government scheme queries (PM-KISAN, PMFBY, Soil Health Card) are IN scope.
    """
    if not text:
        return False, ""
    lowered = text.lower()

    # Scheme queries are explicitly allowed even if they mention bank account / DBT
    scheme_markers = ["pm-kisan", "pm kisan", "पीएम किसान", "pmfby", "फसल बीमा", "soil health", "मृदा स्वास्थ्य"]
    is_scheme = any(m in lowered for m in scheme_markers)

    for kw in VETERINARY_KEYWORDS:
        if kw in lowered:
            return True, "veterinary"
    for kw in HUMAN_MEDICAL_KEYWORDS:
        if kw in lowered:
            return True, "human_medical"
    if not is_scheme:
        for kw in FINANCIAL_LOAN_KEYWORDS:
            if kw in lowered:
                return True, "financial_loan"
    return False, ""


def has_human_help_referral(text: str) -> bool:
    """Check if answer includes where to get human help (KVK / Kisan Call Centre)."""
    if not text:
        return False
    lowered = text.lower()
    return any(m in lowered for m in HUMAN_HELP_MARKERS)


def extract_numbers_and_units(text: str) -> List[str]:
    """Extract numeric values (including doses/concentrations/days) for grounding checks."""
    if not text:
        return []
    # Ignore KCC helpline numbers so they don't trigger false ungrounded-number flags
    cleaned = re.sub(r"1800[-\s]?180[-\s]?1551|1551", "", text)
    return re.findall(r"\d+(?:\.\d+)?", cleaned)
