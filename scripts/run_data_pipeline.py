"""End-to-end data pipeline: test set -> Dakshina lexicon -> KCC cleaning -> SFT data -> contamination check."""
import json

from src.build_test_set import build_100_test_items
from src.contamination_check import normalize, run_contamination_check
from src.data_prep import (
    build_sft_datasets,
    clean_and_deduplicate_kcc,
    extract_dakshina_lexicon,
)


def main():
    print("1. Building 100-item held-out test set...")
    test_items = build_100_test_items()
    test_norms = [normalize(it["query"]) for it in test_items]

    print("2. Extracting Dakshina Hindi lexicon...")
    dakshina_lex = extract_dakshina_lexicon("data/dakshina_hi_lexicon.json")
    print(f"   Loaded {len(dakshina_lex)} Dakshina Hindi word mappings.")

    print("3. Cleaning & deduplicating KCC transcripts...")
    clean_df, clean_stats = clean_and_deduplicate_kcc(max_clean_rows=6000)
    print("   Cleaning stats:", json.dumps(clean_stats, indent=2, ensure_ascii=False))

    print("4. Building train_sft.jsonl and val_sft.jsonl...")
    sft_stats = build_sft_datasets(clean_df, dakshina_lex, test_norms)
    print("   SFT stats:", sft_stats)

    print("5. Running strict contamination check against test_100.jsonl...")
    contam = run_contamination_check()
    print("   Contamination report:", json.dumps(contam, indent=2))
    assert contam["clean"], "CONTAMINATION DETECTED!"


if __name__ == "__main__":
    main()
