"""
Evaluates all three required baselines on data/test_100.jsonl:
  1. simple_rules (no neural model)
  2. base_0.5b (Qwen/Qwen2.5-0.5B-Instruct zero-shot, 4-bit on GTX 1650)
  3. instruct_7b (Qwen/Qwen2.5-7B-Instruct-GGUF zero-shot via llama.cpp)
"""

import argparse
import gc
import json
import os
import time
from typing import Dict, List

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.baseline_rules import predict_task1_rules, predict_task2_rules
from src.eval_metrics import evaluate_predictions
from src.prompts import format_task1_messages, format_task2_messages


def load_test_items(path: str = "data/test_100.jsonl") -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def run_simple_rules(items: List[Dict]) -> Dict:
    t0 = time.perf_counter()
    preds = []
    for it in items:
        preds.append({
            "id": it["id"],
            "task1_raw": predict_task1_rules(it["query"]),
            "task2_raw": predict_task2_rules(it["query"], it["snippet"], it["script"]),
        })
    elapsed = time.perf_counter() - t0
    metrics = evaluate_predictions(items, preds)
    metrics["runtime_sec"] = round(elapsed, 3)
    return {"metrics": metrics, "predictions": preds}


def run_hf_zero_shot(items: List[Dict], model_id: str = "Qwen/Qwen2.5-0.5B-Instruct") -> Dict:
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.eval()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    def gen(messages, max_new_tokens=128):
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_ids = out[0][inputs["input_ids"].shape[1]:]
        return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    t0 = time.perf_counter()
    preds = []
    for it in tqdm(items, desc=f"Eval {model_id}"):
        t1_raw = gen(format_task1_messages(it["query"]), max_new_tokens=96)
        t2_raw = gen(format_task2_messages(it["query"], it["snippet"]), max_new_tokens=140)
        preds.append({"id": it["id"], "task1_raw": t1_raw, "task2_raw": t2_raw})
    elapsed = time.perf_counter() - t0
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 1)
        if torch.cuda.is_available()
        else 0.0
    )

    metrics = evaluate_predictions(items, preds)
    metrics["runtime_sec"] = round(elapsed, 2)
    metrics["peak_vram_mb"] = peak_vram_mb

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"metrics": metrics, "predictions": preds}


def run_7b_gguf_zero_shot(
    items: List[Dict],
    repo_id: str = "Qwen/Qwen2.5-7B-Instruct-GGUF",
    filename: str = "qwen2.5-7b-instruct-q3_k_m.gguf",
) -> Dict:
    from huggingface_hub import hf_hub_download
    from llama_cpp import Llama

    os.makedirs("models/cache", exist_ok=True)
    gguf_path = hf_hub_download(repo_id=repo_id, filename=filename, local_dir="models/cache")
    llm = Llama(model_path=gguf_path, n_ctx=1024, n_threads=8, verbose=False)

    t0 = time.perf_counter()
    preds = []
    for it in tqdm(items, desc=f"Eval {filename}"):
        r1 = llm.create_chat_completion(
            messages=format_task1_messages(it["query"]),
            max_tokens=96,
            temperature=0.0,
        )
        t1_raw = r1["choices"][0]["message"]["content"].strip()

        r2 = llm.create_chat_completion(
            messages=format_task2_messages(it["query"], it["snippet"]),
            max_tokens=140,
            temperature=0.0,
        )
        t2_raw = r2["choices"][0]["message"]["content"].strip()
        preds.append({"id": it["id"], "task1_raw": t1_raw, "task2_raw": t2_raw})
    elapsed = time.perf_counter() - t0
    metrics = evaluate_predictions(items, preds)
    metrics["runtime_sec"] = round(elapsed, 2)
    del llm
    gc.collect()
    return {"metrics": metrics, "predictions": preds}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--which", choices=["rules", "base05b", "7b", "all"], default="all")
    args = parser.parse_args()

    os.makedirs("outputs", exist_ok=True)
    items = load_test_items()

    if args.which in ("rules", "all"):
        res = run_simple_rules(items)
        with open("outputs/baseline_rules.json", "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print("Baseline 1 (simple_rules):", json.dumps(res["metrics"], indent=2))

    if args.which in ("base05b", "all"):
        res = run_hf_zero_shot(items, "Qwen/Qwen2.5-0.5B-Instruct")
        with open("outputs/baseline_base05b.json", "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print("Baseline 2 (base_0.5b):", json.dumps(res["metrics"], indent=2))

    if args.which in ("7b", "all"):
        res = run_7b_gguf_zero_shot(items)
        with open("outputs/baseline_7b.json", "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print("Baseline 3 (instruct_7b):", json.dumps(res["metrics"], indent=2))


if __name__ == "__main__":
    main()
