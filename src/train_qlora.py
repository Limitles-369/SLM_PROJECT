"""
QLoRA fine-tuning of Qwen/Qwen2.5-0.5B-Instruct on GTX 1650 (4 GB VRAM).
Saves LoRA adapter to models/qwen25_05b_agri_lora and training/eval loss logs to outputs/training_history.json.
"""

import json
import os
import time
from typing import Dict, List

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer

from src.prompts import format_task1_messages, format_task2_messages

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
OUTPUT_DIR = "models/qwen25_05b_agri_lora"


def load_sft_jsonl(path: str, max_samples: int = 0) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    if max_samples and len(rows) > max_samples:
        t1 = [r for r in rows if r["task"] == "task1"][: max_samples // 2]
        t2 = [r for r in rows if r["task"] == "task2"][: max_samples - len(t1)]
        rows = t1 + t2
        import random
        random.Random(42).shuffle(rows)
    return rows


def to_chat_text(example: Dict, tokenizer) -> Dict:
    if example["task"] == "task1":
        msgs = format_task1_messages(example["query"])
    else:
        msgs = format_task2_messages(example["query"], example["snippet"])
    msgs.append({"role": "assistant", "content": example["target"]})
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    return {"text": text}


def main():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_raw = load_sft_jsonl("data/train_sft.jsonl", max_samples=640)
    val_raw = load_sft_jsonl("data/val_sft.jsonl", max_samples=100)

    train_ds = Dataset.from_list(train_raw).map(
        lambda x: to_chat_text(x, tokenizer), remove_columns=list(train_raw[0].keys())
    ).filter(lambda x: len(tokenizer(x["text"])["input_ids"]) <= 512)
    val_ds = Dataset.from_list(val_raw).map(
        lambda x: to_chat_text(x, tokenizer), remove_columns=list(val_raw[0].keys())
    ).filter(lambda x: len(tokenizer(x["text"])["input_ids"]) <= 512)
    print(f"Filtered <=512 tokens: train={len(train_ds)}, val={len(val_ds)}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        dtype=torch.float16,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    for _, param in model.named_parameters():
        if param.requires_grad:
            param.data = param.data.to(torch.float32)
        elif param.dtype == torch.bfloat16:
            param.data = param.data.to(torch.float16)
    model.print_trainable_parameters()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    sft_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=1,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=2,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        logging_steps=20,
        eval_strategy="steps",
        eval_steps=40,
        save_strategy="steps",
        save_steps=40,
        save_total_limit=2,
        fp16=False,
        bf16=False,
        max_length=512,
        dataset_text_field="text",
        report_to="none",
        seed=42,
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=sft_args,
    )

    t0 = time.perf_counter()
    trainer.train()
    train_sec = round(time.perf_counter() - t0, 1)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 1)
        if torch.cuda.is_available()
        else 0.0
    )

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    history = {
        "model_id": MODEL_ID,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "train_time_sec": train_sec,
        "peak_vram_mb": peak_vram_mb,
        "log_history": trainer.state.log_history,
    }
    with open("outputs/training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Training complete in {train_sec}s | Peak VRAM: {peak_vram_mb} MB")


if __name__ == "__main__":
    main()
