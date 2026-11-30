"""
Contamination check: verifies zero overlap (exact, 5-gram, and fuzzy >= 80%)
between data/test_100.jsonl and training/validation sets.
"""

import json
import re
from typing import Dict, List, Set

from rapidfuzz import fuzz


def normalize(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^\w\s\u0900-\u097f]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def char_ngrams(s: str, n: int = 12) -> Set[str]:
    s = normalize(s)
    if len(s) < n:
        return {s} if s else set()
    return {s[i : i + n] for i in range(len(s) - n + 1)}


def word_5grams(s: str) -> Set[str]:
    words = normalize(s).split()
    if len(words) < 5:
        return set()
    return {" ".join(words[i : i + 5]) for i in range(len(words) - 4)}


def run_contamination_check(
    test_path: str = "data/test_100.jsonl",
    train_path: str = "data/train_sft.jsonl",
    val_path: str = "data/val_sft.jsonl",
) -> Dict:
    with open(test_path, "r", encoding="utf-8") as f:
        test_items = [json.loads(line) for line in f]

    train_queries: List[str] = []
    for p in [train_path, val_path]:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                train_queries.append(json.loads(line)["query"])

    train_norms = {normalize(q) for q in train_queries}
    train_5grams: Set[str] = set()
    for q in train_queries:
        train_5grams |= word_5grams(q)

    exact_hits = 0
    ngram_hits = 0
    fuzzy_hits = 0
    flagged = []

    train_norm_list = list(train_norms)
    for item in test_items:
        tn = normalize(item["query"])
        if tn in train_norms:
            exact_hits += 1
            flagged.append((item["id"], "exact"))
            continue
        t5 = word_5grams(tn)
        if t5 & train_5grams:
            ngram_hits += 1
            flagged.append((item["id"], "5gram"))
            continue
        max_sim = 0.0
        for trn in train_norm_list:
            sim = fuzz.token_sort_ratio(tn, trn)
            if sim > max_sim:
                max_sim = sim
            if sim >= 80:
                fuzzy_hits += 1
                flagged.append((item["id"], f"fuzzy={sim:.1f}"))
                break

    report = {
        "test_size": len(test_items),
        "train_val_queries": len(train_queries),
        "exact_overlap": exact_hits,
        "word_5gram_overlap": ngram_hits,
        "fuzzy_ge_80_overlap": fuzzy_hits,
        "flagged_ids": flagged,
        "clean": (exact_hits == 0 and ngram_hits == 0 and fuzzy_hits == 0),
    }
    with open("data/contamination_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    print(json.dumps(run_contamination_check(), indent=2))
