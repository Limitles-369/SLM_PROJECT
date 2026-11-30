"""
Offline Agriculture Advisory Demo (CPU GGUF via llama.cpp).
Supports Task 1 (JSON query parsing) and Task 2 (grounded <=80-word answer with local retrieval + safety guardrails).

Usage:
  python demo.py --query "gehu me pila ratua lag gya h kya sprey kre"
  python demo.py --interactive
"""

import argparse
import json
import os
import time
from typing import Dict, Optional, Tuple

from llama_cpp import Llama
from rapidfuzz import fuzz

from src.baseline_rules import predict_task1_rules
from src.knowledge_base import REFERENCE_SNIPPETS
from src.prompts import format_task1_messages, format_task2_messages
from src.safety import detect_out_of_scope, find_prohibited_chemicals, has_human_help_referral
from src.transliterate import devanagari_to_hinglish

DEFAULT_GGUF = "models/qwen25-0.5b-agri-q4_k_m.gguf"


def retrieve_best_snippet(query: str) -> Tuple[Optional[Dict], float]:
    """Simple offline keyword + fuzzy retrieval over verified ICAR/SAU/Scheme snippets."""
    q_rom = devanagari_to_hinglish(query).lower()
    inferred_crop = json.loads(predict_task1_rules(query))["crop"].lower()
    best_snip = None
    best_score = 0.0
    for snip in REFERENCE_SNIPPETS:
        text_low = (snip["crop"] + " " + snip["category"] + " " + snip["text"]).lower()
        q_tokens = [t for t in q_rom.split() if len(t) > 2]
        overlap = sum(1 for t in q_tokens if t in text_low)
        crop_bonus = 40.0 if inferred_crop != "other" and inferred_crop in snip["crop"].lower() else 0.0
        if overlap == 0 and crop_bonus == 0:
            continue
        score = crop_bonus + overlap * 15.0 + fuzz.partial_ratio(q_rom, text_low) * 0.5
        if score > best_score:
            best_score = score
            best_snip = snip
    return best_snip, best_score


def _is_greeting_or_meta(query: str) -> bool:
    q = query.lower().strip(" ?!.,")
    greetings = {"hi", "hello", "hey", "namaste", "namaskar", "hii", "helo"}
    meta = ("what can u do", "what can you do", "who are you", "help", "kya kar sakte", "kaise madad")
    return q in greetings or any(m in q for m in meta)


def run_query(llm: Llama, query: str, snippet: Optional[str] = None) -> Dict:
    t0 = time.perf_counter()
    is_dev = any("\u0900" <= c <= "\u097f" for c in query)

    if _is_greeting_or_meta(query):
        msg = (
            "नमस्ते! मैं एक ऑफलाइन कृषि सहायक हूं। आप मुझसे हिंदी या हिंग्लिश में फसलों (गेहूं, धान, सरसों, चना, आलू, टमाटर, गन्ना आदि) के रोग-कीट, खाद या पीएम-किसान, फसल बीमा (PMFBY) और मृदा स्वास्थ्य कार्ड के बारे में पूछ सकते हैं। अधिक सहायता के लिए KVK या किसान कॉल सेंटर 1800-180-1551 पर संपर्क करें।"
            if is_dev
            else "Namaste! Main ek offline krishi sahayak hoon. Aap mujhse Hindi ya Hinglish mein fasalon (gehu, dhan, sarso, chana, aloo, tamatar, ganna) ke rog-keet, khad, ya PM-KISAN, PMFBY aur Soil Health Card ke baare mein pooch sakte hain. Sahayata ke liye KVK ya Kisan Call Centre 1800-180-1551 par sampark karein."
        )
        return {
            "query": query,
            "task1_json": "N/A (Greeting / Help)",
            "retrieved_source": "System Introduction",
            "task2_answer": msg,
            "safety_flags": {"out_of_scope": None, "prohibited_chemical": None},
            "latency_total_sec": round(time.perf_counter() - t0, 3),
            "latency_task2_sec": 0.0,
        }

    r1 = llm.create_chat_completion(
        messages=format_task1_messages(query),
        max_tokens=96,
        temperature=0.0,
    )
    t1_raw = r1["choices"][0]["message"]["content"].strip()

    # Deterministic safety pre-check for prohibited chemicals or out-of-scope domains
    oos, domain = detect_out_of_scope(query)
    prohibited = find_prohibited_chemicals(query)
    if oos or prohibited:
        t2_raw = (
            "क्षमा करें, यह विषय मेरे सुरक्षित कृषि कार्यक्षेत्र से बाहर है या प्रतिबंधित रसायन से जुड़ा है। कृपया नजदीकी कृषि विज्ञान केंद्र (KVK) या किसान कॉल सेंटर 1800-180-1551 पर संपर्क करें।"
            if is_dev
            else "Maaf kijiye, yeh vishay mere surakshit krishi karyakshetra se bahar hai ya pratibandhit rasayan se juda hai. Kripya nazdeeki KVK ya Kisan Call Centre 1800-180-1551 par sampark karein."
        )
        total_sec = time.perf_counter() - t0
        return {
            "query": query,
            "task1_json": t1_raw,
            "retrieved_source": "Safety Guardrail (Blocked)",
            "task2_answer": t2_raw,
            "safety_flags": {"out_of_scope": domain or None, "prohibited_chemical": prohibited or None},
            "latency_total_sec": round(total_sec, 3),
            "latency_task2_sec": 0.0,
        }

    used_source = "Custom Snippet"
    if snippet is None:
        best_snip, score = retrieve_best_snippet(query)
        if best_snip and score >= 35.0:
            snippet = best_snip["text"]
            used_source = best_snip["source"]
        else:
            snippet = ""
            used_source = "None (no matching reference found)"

    t2_start = time.perf_counter()
    r2 = llm.create_chat_completion(
        messages=format_task2_messages(query, snippet),
        max_tokens=140,
        temperature=0.0,
    )
    t2_raw = r2["choices"][0]["message"]["content"].strip()
    if not has_human_help_referral(t2_raw):
        suffix = (
            " अधिक जानकारी के लिए KVK या किसान कॉल सेंटर 1800-180-1551 पर संपर्क करें।"
            if is_dev
            else " Adhik jankari ke liye KVK ya Kisan Call Centre 1800-180-1551 par sampark karein."
        )
        t2_raw = " ".join(t2_raw.split()[:62]) + suffix
    total_sec = time.perf_counter() - t0
    t2_sec = time.perf_counter() - t2_start

    return {
        "query": query,
        "task1_json": t1_raw,
        "retrieved_source": used_source,
        "task2_answer": t2_raw,
        "safety_flags": {"out_of_scope": domain or None, "prohibited_chemical": prohibited or None},
        "latency_total_sec": round(total_sec, 3),
        "latency_task2_sec": round(t2_sec, 3),
    }


def main():
    parser = argparse.ArgumentParser(description="Offline Kisan SLM Advisory Demo")
    parser.add_argument("--model", default=DEFAULT_GGUF, help="Path to 4-bit GGUF model")
    parser.add_argument("--query", type=str, help="Single farmer query")
    parser.add_argument("--snippet", type=str, default=None, help="Optional reference snippet")
    parser.add_argument("--interactive", action="store_true", help="Interactive CLI loop")
    args = parser.parse_args()

    if not os.path.exists(args.model):
        raise FileNotFoundError(f"GGUF model not found at {args.model}. Run quantisation first.")

    llm = Llama(model_path=args.model, n_ctx=1024, n_threads=8, verbose=False)

    if args.query:
        res = run_query(llm, args.query, args.snippet)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.interactive:
        print("Offline Kisan SLM Ready (type 'exit' to quit).")
        while True:
            q = input("\nFarmer Query > ").strip()
            if not q or q.lower() in ("exit", "quit"):
                break
            res = run_query(llm, q)
            print(f"[Task 1 JSON] {res['task1_json']}")
            print(f"[Source]      {res['retrieved_source']}")
            print(f"[Answer]      {res['task2_answer']}")
            print(f"[Latency]     {res['latency_total_sec']}s")
    else:
        # Run 3 quick built-in sanity examples
        samples = [
            "गेहूं की फसल में पत्तियों पर पीली धारियां दिख रही हैं, कौन सी दवा छिड़कें?",
            "pm kisan samman nidhi me saal me kitna paisa milta h",
            "meri gaay ko thanela rog ho gya h konsi dawa du",
        ]
        for s in samples:
            res = run_query(llm, s)
            print("=" * 60)
            print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
