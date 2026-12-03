#!/usr/bin/env python3
"""Run Qwen2.5-7B-Instruct + LoRA adapter on the editorial benchmark.

Usage:
    /path/to/llamafactory/bin/python benchmark/run_local_qwen25_7b_lora_baseline.py \
        --adapter /path/to/lora/adapter
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from run_gpt55_baseline import build_user_prompt, load_jsonl, split_title_article

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = Path(
    "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hlsc02-3a/3A/multimodal/"
    "xiaozhiyou/models/Qwen2.5-7B-Instruct"
)
DEFAULT_ADAPTER = Path(
    "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hlsc02-3a/3A/multimodal/"
    "xiaozhiyou/models/Qwen2.5-7B-Instruct-pengpai-lora"
)
DEFAULT_INPUT = HERE / "pengpai_shelun_benchmark_100.jsonl"
DEFAULT_OUTPUT = HERE / "results" / "Qwen2.5-7B-Instruct-pengpai-lora_generations.jsonl"
MODEL_NAME = "Qwen2.5-7B-Instruct-pengpai-lora"


def append_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        f.flush()


def existing_rows(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {row["benchmark_id"]: row for row in load_jsonl(path) if row.get("benchmark_id")}


def canonicalize(path: Path, order: dict[str, int]) -> None:
    rows = sorted(existing_rows(path).values(), key=lambda row: order.get(row["benchmark_id"], 10**9))
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def batches(rows: list[dict], size: int):
    for start in range(0, len(rows), size):
        yield start, rows[start: start + size]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Qwen2.5-7B + LoRA editorial baseline")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-input-tokens", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--greedy", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.model.is_dir():
        raise FileNotFoundError(f"base model not found: {args.model}")
    if not args.adapter.is_dir():
        raise FileNotFoundError(f"LoRA adapter not found: {args.adapter}")

    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    except ImportError as exc:
        print("ERROR: transformers/peft environment required.", file=sys.stderr)
        raise SystemExit(2) from exc

    all_rows = load_jsonl(args.input)
    ids = [row.get("benchmark_id") for row in all_rows]
    if any(not item for item in ids) or len(ids) != len(set(ids)):
        raise ValueError("benchmark_id missing or duplicated")
    order = {row["benchmark_id"]: i for i, row in enumerate(all_rows)}
    selected = all_rows[args.start:]
    if args.limit:
        selected = selected[:args.limit]
    done = existing_rows(args.output)
    todo = [row for row in selected if row["benchmark_id"] not in done]
    print(
        f"model={args.model.name} adapter={args.adapter.name} "
        f"selected={len(selected)} existing={len(done)} todo={len(todo)} "
        f"device={args.device} batch_size={args.batch_size}",
        flush=True,
    )
    if not todo:
        canonicalize(args.output, order)
        return 0

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device required")
    set_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    load_started = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(base_model, args.adapter, local_files_only=True)
    model = model.to(args.device)
    model.eval()
    load_seconds = time.monotonic() - load_started
    print(
        f"loaded_in={load_seconds:.1f}s dtype={next(model.parameters()).dtype} "
        f"gpu={torch.cuda.get_device_name(torch.device(args.device))}",
        flush=True,
    )

    terminators = [tokenizer.eos_token_id]
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id not in terminators:
        terminators.append(im_end_id)

    run_started = time.monotonic()
    completed = 0
    for batch_index, (_, batch_rows) in enumerate(batches(todo, args.batch_size), 1):
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": build_user_prompt(row)}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for row in batch_rows
        ]
        encoded = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_input_tokens,
            add_special_tokens=False,
        ).to(args.device)
        input_width = encoded["input_ids"].shape[1]
        input_lengths = encoded["attention_mask"].sum(dim=1).tolist()

        generate_kwargs = {
            "max_new_tokens": args.max_new_tokens,
            "eos_token_id": terminators,
            "pad_token_id": tokenizer.pad_token_id,
            "do_sample": not args.greedy,
            "use_cache": True,
        }
        if not args.greedy:
            generate_kwargs.update(temperature=args.temperature, top_p=args.top_p)

        batch_started = time.monotonic()
        with torch.inference_mode():
            outputs = model.generate(**encoded, **generate_kwargs)
        torch.cuda.synchronize(torch.device(args.device))
        batch_seconds = time.monotonic() - batch_started

        generated_ids = outputs[:, input_width:]
        decoded = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        batch_results = []
        total_output_tokens = 0
        for row, raw, input_tokens, ids_out in zip(batch_rows, decoded, input_lengths, generated_ids):
            raw = raw.strip()
            output_tokens = int((ids_out != tokenizer.pad_token_id).sum().item())
            total_output_tokens += output_tokens
            title, article = split_title_article(raw)
            chinese_chars = len(re.findall(r"[一-鿿]", article))
            finish_reason = "length" if output_tokens >= args.max_new_tokens else "stop"
            batch_results.append({
                "benchmark_id": row["benchmark_id"],
                "model": MODEL_NAME,
                "model_path": str(args.model.resolve()),
                "adapter_path": str(args.adapter.resolve()),
                "instruction": row["instruction"],
                "input": row["input"],
                "candidate_output": {"title": title, "article": article, "raw_output": raw},
                "reference_output": row["reference_output"],
                "metadata": row.get("metadata", {}),
                "inference": {
                    "batch_index": batch_index,
                    "batch_size": len(batch_rows),
                    "batch_latency_seconds": round(batch_seconds, 3),
                    "latency_seconds": round(batch_seconds, 3),
                    "finish_reason": finish_reason,
                    "usage": {
                        "prompt_tokens": int(input_tokens),
                        "completion_tokens": output_tokens,
                        "total_tokens": int(input_tokens) + output_tokens,
                    },
                    "chinese_characters": chinese_chars,
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                    "generation_config": {
                        "do_sample": not args.greedy,
                        "temperature": None if args.greedy else args.temperature,
                        "top_p": None if args.greedy else args.top_p,
                        "max_new_tokens": args.max_new_tokens,
                        "seed": args.seed,
                    },
                },
            })
        append_rows(args.output, batch_results)
        completed += len(batch_results)
        speed = total_output_tokens / max(batch_seconds, 1e-6)
        print(
            f"OK batch={batch_index:02d} completed={completed:03d}/{len(todo):03d} "
            f"batch_s={batch_seconds:.1f} output_tok_s={speed:.1f}",
            flush=True,
        )

    canonicalize(args.output, order)
    elapsed = time.monotonic() - run_started
    total_now = len(existing_rows(args.output))
    print(
        f"DONE total_success={total_now}/{len(all_rows)} generation_elapsed={elapsed:.1f}s "
        f"load_seconds={load_seconds:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
