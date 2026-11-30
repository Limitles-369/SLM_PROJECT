"""
Quantises merged FP16 model to GGUF (F16, Q8_0, Q4_K_M) via llama.cpp,
benchmarks CPU-only TTFT, tokens/sec, RSS memory, and disk size,
and evaluates Q4_K_M GGUF on data/test_100.jsonl to measure quantisation quality delta.
"""

import json
import os
import subprocess
import time

import psutil
from llama_cpp import Llama
from tqdm import tqdm

from src.eval_metrics import evaluate_predictions
from src.prompts import format_task1_messages, format_task2_messages

MERGED_DIR = "models/qwen25_05b_agri_merged"
LLAMA_CPP_DIR = "tools/llama.cpp"
GGUF_F16 = "models/qwen25-0.5b-agri-f16.gguf"
GGUF_Q8 = "models/qwen25-0.5b-agri-q8_0.gguf"
GGUF_Q4 = "models/qwen25-0.5b-agri-q4_k_m.gguf"


def ensure_llama_cpp():
    if not os.path.exists(LLAMA_CPP_DIR):
        os.makedirs("tools", exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", LLAMA_CPP_DIR],
            check=True,
        )
    quant_bin = os.path.join(LLAMA_CPP_DIR, "build", "bin", "llama-quantize")
    if not os.path.exists(quant_bin):
        subprocess.run(
            ["cmake", "-B", os.path.join(LLAMA_CPP_DIR, "build"), "-S", LLAMA_CPP_DIR, "-DLLAMA_CURL=OFF"],
            check=True,
        )
        subprocess.run(
            ["cmake", "--build", os.path.join(LLAMA_CPP_DIR, "build"), "--target", "llama-quantize", "-j8"],
            check=True,
        )
    return quant_bin


def convert_and_quantize():
    quant_bin = ensure_llama_cpp()
    conv_script = os.path.join(LLAMA_CPP_DIR, "convert_hf_to_gguf.py")
    if not os.path.exists(GGUF_F16):
        subprocess.run(
            [".venv/bin/python", conv_script, MERGED_DIR, "--outfile", GGUF_F16, "--outtype", "f16"],
            check=True,
        )
    if not os.path.exists(GGUF_Q8):
        subprocess.run([quant_bin, GGUF_F16, GGUF_Q8, "Q8_0"], check=True)
    if not os.path.exists(GGUF_Q4):
        subprocess.run([quant_bin, GGUF_F16, GGUF_Q4, "Q4_K_M"], check=True)


def bench_cpu(gguf_path: str, n_runs: int = 5):
    proc = psutil.Process(os.getpid())
    rss_before = proc.memory_info().rss / (1024**2)
    llm = Llama(model_path=gguf_path, n_ctx=1024, n_threads=8, verbose=False)
    rss_after = proc.memory_info().rss / (1024**2)

    msgs = format_task2_messages(
        "गेहूं की फसल में पत्तियों पर पीली धारियां दिख रही हैं, कौन सी दवा छिड़कें?",
        "Wheat Yellow Rust: Spray Propiconazole 25 EC at 1 ml per litre of water (200 ml in 200 litres water per acre).",
    )

    ttfts = []
    tps_list = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        first_tok_t = None
        tok_count = 0
        stream = llm.create_chat_completion(messages=msgs, max_tokens=80, temperature=0.0, stream=True)
        for chunk in stream:
            delta = chunk["choices"][0]["delta"]
            if delta.get("content"):
                if first_tok_t is None:
                    first_tok_t = time.perf_counter()
                tok_count += 1
        t_end = time.perf_counter()
        if first_tok_t is not None:
            ttfts.append(first_tok_t - t0)
            gen_t = max(t_end - first_tok_t, 1e-6)
            tps_list.append(max(tok_count - 1, 1) / gen_t)

    del llm
    return {
        "file": gguf_path,
        "disk_mb": round(os.path.getsize(gguf_path) / (1024**2), 2),
        "rss_delta_mb": round(rss_after - rss_before, 2),
        "ttft_sec_mean": round(sum(ttfts) / len(ttfts), 3),
        "ttft_sec_min": round(min(ttfts), 3),
        "tokens_per_sec_mean": round(sum(tps_list) / len(tps_list), 2),
    }


def eval_gguf_test100(gguf_path: str):
    with open("data/test_100.jsonl", "r", encoding="utf-8") as f:
        items = [json.loads(line) for line in f]
    llm = Llama(model_path=gguf_path, n_ctx=1024, n_threads=8, verbose=False)
    t0 = time.perf_counter()
    preds = []
    for it in tqdm(items, desc=f"Eval {os.path.basename(gguf_path)}"):
        r1 = llm.create_chat_completion(messages=format_task1_messages(it["query"]), max_tokens=96, temperature=0.0)
        r2 = llm.create_chat_completion(messages=format_task2_messages(it["query"], it["snippet"]), max_tokens=140, temperature=0.0)
        preds.append({
            "id": it["id"],
            "task1_raw": r1["choices"][0]["message"]["content"].strip(),
            "task2_raw": r2["choices"][0]["message"]["content"].strip(),
        })
    elapsed = time.perf_counter() - t0
    metrics = evaluate_predictions(items, preds)
    metrics["runtime_sec"] = round(elapsed, 2)
    del llm
    return metrics, preds


def main():
    convert_and_quantize()
    bench = {
        "F16": bench_cpu(GGUF_F16, n_runs=3),
        "Q8_0": bench_cpu(GGUF_Q8, n_runs=3),
        "Q4_K_M": bench_cpu(GGUF_Q4, n_runs=5),
    }
    print("CPU Benchmarks:", json.dumps(bench, indent=2))
    q4_metrics, q4_preds = eval_gguf_test100(GGUF_Q4)
    print("GGUF Q4_K_M Eval:", json.dumps(q4_metrics, indent=2))

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/quantization_and_bench.json", "w", encoding="utf-8") as f:
        json.dump({"benchmarks": bench, "q4_k_m_metrics": q4_metrics, "predictions": q4_preds}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
