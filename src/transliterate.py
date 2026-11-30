"""
Devanagari -> Roman (Hinglish) transliteration using AI4Bharat/Google Dakshina
lexicon with a phonetic fallback and realistic farmer-SMS noise injection.
"""

import os
import random
import re
from typing import Dict, Optional

# Basic Devanagari to Roman phonetic mapping (colloquial Hinglish style)
_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh",
    "ष": "sh", "स": "s", "ह": "h",
    "क़": "q", "ख़": "kh", "ग़": "gh", "ज़": "z", "ड़": "d", "ढ़": "dh", "फ़": "f",
}

_VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo",
    "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
    "अं": "an", "अः": "ah",
}

_MATRAS = {
    "ा": "a", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo",
    "ृ": "ri", "े": "e", "ै": "ai", "ो": "o", "ौ": "au",
    "ं": "n", "ँ": "n", "ः": "h", "्": "",
}

_HALANT = "्"


def phonetic_transliterate_word(word: str) -> str:
    """Fallback phonetic Devanagari -> Roman transliteration for OOV words."""
    if not any("\u0900" <= ch <= "\u097f" for ch in word):
        return word

    out = []
    n = len(word)
    i = 0
    while i < n:
        ch = word[i]
        # Handle nukta combinations
        if i + 1 < n and word[i + 1] == "़" and (ch + "़") in _CONSONANTS:
            cons = _CONSONANTS[ch + "़"]
            i += 2
            nxt = word[i] if i < n else ""
            if nxt in _MATRAS:
                out.append(cons + _MATRAS[nxt])
                i += 1
            elif i == n:
                out.append(cons)  # schwa deletion at word end
            else:
                out.append(cons + "a")
            continue

        if ch in _CONSONANTS:
            cons = _CONSONANTS[ch]
            nxt = word[i + 1] if i + 1 < n else ""
            if nxt == _HALANT:
                out.append(cons)
                i += 2
            elif nxt in _MATRAS:
                out.append(cons + _MATRAS[nxt])
                i += 2
            elif i + 1 == n:
                # Word-final schwa deletion in Hindi
                out.append(cons)
                i += 1
            else:
                out.append(cons + "a")
                i += 1
        elif ch in _VOWELS:
            out.append(_VOWELS[ch])
            i += 1
        elif ch in _MATRAS:
            out.append(_MATRAS[ch])
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def load_dakshina_lexicon(tsv_path: str) -> Dict[str, str]:
    """Load Devanagari -> most frequent Roman word mapping from Dakshina lexicon."""
    lex: Dict[str, Tuple[str, int]] = {}
    if not os.path.exists(tsv_path):
        return {}
    with open(tsv_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            native, roman, count_str = parts[0], parts[1], parts[2]
            try:
                cnt = int(count_str)
            except ValueError:
                cnt = 1
            prev = lex.get(native)
            if prev is None or cnt > prev[1]:
                lex[native] = (roman, cnt)
    return {k: v[0] for k, v in lex.items()}


def devanagari_to_hinglish(
    text: str,
    dakshina_lex: Optional[Dict[str, str]] = None,
    add_noise: bool = False,
    rng: Optional[random.Random] = None,
) -> str:
    """Convert Devanagari Hindi text to Roman-script Hinglish, optionally with farmer-SMS typos."""
    if not text:
        return ""
    tokens = re.findall(r"[\u0900-\u097f]+|[a-zA-Z0-9]+|[^\w\s]|\s+", text)
    out = []
    for tok in tokens:
        if any("\u0900" <= c <= "\u097f" for c in tok):
            if dakshina_lex and tok in dakshina_lex:
                rom = dakshina_lex[tok]
            else:
                rom = phonetic_transliterate_word(tok)
            if add_noise and rng is not None:
                rom = _inject_roman_noise(rom, rng)
            out.append(rom)
        else:
            out.append(tok)
    res = "".join(out)
    if add_noise:
        # Remove punctuation and lowercase like real mobile farmer queries
        res = re.sub(r"[।?!,;:\"'()]+", " ", res)
        res = re.sub(r"\s+", " ", res).strip().lower()
    return res


def _inject_roman_noise(word: str, rng: random.Random) -> str:
    """Inject realistic Indian mobile typing variations (vowel swaps, dropped punctuation)."""
    if len(word) <= 3:
        return word
    r = rng.random()
    if r < 0.15:
        word = word.replace("ee", "i").replace("oo", "u")
    elif r < 0.25:
        word = word.replace("ph", "f").replace("v", "w")
    elif r < 0.32 and len(word) > 5:
        # Drop one internal vowel
        for i in range(1, len(word) - 1):
            if word[i] in "aeiou":
                word = word[:i] + word[i + 1 :]
                break
    return word
