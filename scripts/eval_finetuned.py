"""
Evaluates the QLoRA fine-tuned Qwen2.5-0.5B-Instruct model (4-bit PyTorch) on data/test_100.jsonl,
and merges LoRA weights into FP16 for GGUF conversion.
"""

import argparse
import gc
import json
import os
import time

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.eval_metrics import evaluate_predictions
from src.prompts import format_task1_messages, format_task2_messages

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_DIR = "models/qwen25_05b_agri_lora"
MERGED_DIR = "models/qwen25_05b_agri_merged"


def eval_adapter(test_path: str = "data/test_100.jsonl"):
    with open(test_path, "r", encoding="utf-8") as f:
        items = [json.loads(line) for line in f]

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, quantization_config=bnb_config, device_map="auto"
    )
    model = PeftModel.from_pretrained(base, ADAPTER_DIR)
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
    for it in tqdm(items, desc="Eval QLoRA 0.5B"):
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

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/finetuned_qlora_eval.json", "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics, "predictions": preds}, f, ensure_ascii=False, indent=2)
    print("Fine-tuned QLoRA 0.5B:", json.dumps(metrics, indent=2))

    del model, base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def merge_for_gguf():
    print("Merging LoRA adapter into FP16 model for GGUF conversion...")
    os.makedirs(MERGED_DIR, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.float16, device_map="cpu"
    )
    model = PeftModel.from_pretrained(base, ADAPTER_DIR)
    merged = model.merge_and_unload()
    merged.save_pretrained(MERGED_DIR, safe_serialization=True)
    tokenizer.save_pretrained(MERGED_DIR)
    print(f"Merged model saved to {MERGED_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    eval_adapter()
    if args.merge:
        merge_for_gguf()
