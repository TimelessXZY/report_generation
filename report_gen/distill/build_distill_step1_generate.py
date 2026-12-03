#!/usr/bin/env python3
"""Step 1: 用 GPT-5.5 基于草稿生成社论（不传原文）。

输入: pengpai_shelun_with_draft.jsonl（1200条）
输出: distill/distill_generations.jsonl

每条输出格式:
{
  "contId": "...",
  "topic": "...",
  "draft": {...},
  "ground_truth": {"title": "...", "content": "..."},
  "gpt55_output": {"title": "...", "article": "...", "raw_output": "..."},
  "inference": {"model": "gpt-5.5", "generated_at": "...", "usage": {...},
                "latency_seconds": ..., "finish_reason": "..."}
}

运行:
    export AIGC_API_KEY='...'
    python distill/build_distill_step1_generate.py
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import requests

HERE     = Path(__file__).resolve().parent          # report_gen/distill/
ROOT     = HERE.parent                              # report_gen/
DATA_DIR = ROOT / "pengpai_shelun"                  # 所有数据集统一存放目录

DEFAULT_INPUT    = DATA_DIR / "pengpai_shelun_with_draft.jsonl"
DEFAULT_BENCH    = ROOT / "benchmark" / "pengpai_shelun_benchmark_100.jsonl"
DEFAULT_OUTPUT   = DATA_DIR / "distill_generations.jsonl"
DEFAULT_FAILURES = DATA_DIR / "distill_gen_failures.jsonl"
DEFAULT_BASE_URL = "https://aigc.sankuai.com/v1/openai/native"
API_KEY_ENV = "AIGC_API_KEY"

WRITE_LOCK = threading.Lock()
THREAD_LOCAL = threading.local()

INSTRUCTION = (
    "你是澎湃新闻社论编辑。请严格依据下面的无风格结构化写作草稿，"
    "在不遗漏、不虚构关键事实的前提下，"
    "写成一篇结构完整、论证清晰、语气克制且具有澎湃社论风格的文章；"
    "只输出标题和正文。"
)


# ── 工具函数 ──────────────────────────────────────────────────────────────

def get_session() -> requests.Session:
    s = getattr(THREAD_LOCAL, "session", None)
    if s is None:
        s = requests.Session()
        THREAD_LOCAL.session = s
    return s


def endpoint(base_url: str) -> str:
    base = base_url.rstrip("/")
    return base if base.endswith("/chat/completions") else base + "/chat/completions"


def split_title_article(raw: str) -> tuple[str | None, str]:
    """从模型输出中拆出标题和正文（best-effort）。"""
    import re
    text = raw.strip()
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3:
            text = "\n".join(lines[1:-1]).strip()
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if not lines:
        return None, ""
    first = re.sub(r"^#{1,6}\s*", "", lines[0]).strip()
    first = re.sub(r"^(?:标题|题目)\s*[：:]\s*", "", first).strip()
    first = re.sub(r"^\*\*(.*?)\*\*$", r"\1", first).strip()
    first_is_title = (
        first.startswith("【社论】")
        or (len(first) <= 45 and not re.search(r"[。！？!?]$", first))
    )
    if first_is_title and len(lines) >= 2:
        return first, "\n".join(lines[1:]).strip()
    return None, text


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with WRITE_LOCK, path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        f.flush()


def existing_cont_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids = set()
    for row in load_jsonl(path):
        if row.get("contId"):
            ids.add(row["contId"])
    return ids


def build_prompt(draft: dict) -> str:
    draft_json = json.dumps(draft, ensure_ascii=False, indent=2)
    return f"{INSTRUCTION}\n\n【无风格结构化写作草稿】\n{draft_json}"


# ── 单条请求 ──────────────────────────────────────────────────────────────

def request_once(prompt: str, *, api_key: str, base_url: str,
                  model: str, max_tokens: int, timeout: float):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
    }
    started = time.monotonic()
    resp = get_session().post(
        endpoint(base_url),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=timeout,
    )
    latency = time.monotonic() - started
    if resp.status_code >= 400:
        raise requests.HTTPError(
            f"HTTP {resp.status_code}: {resp.text[:400]}", response=resp
        )
    rj = resp.json()
    choice = rj["choices"][0]
    content = choice["message"]["content"].strip()
    finish_reason = choice.get("finish_reason")
    usage = rj.get("usage", {})
    return content, finish_reason, usage, latency


def generate_one(row: dict, args: argparse.Namespace, api_key: str) -> dict:
    """生成一条，带重试。"""
    prompt = build_prompt(row["draft"])
    last_error = ""
    started = time.monotonic()
    for attempt in range(1, args.max_retries + 1):
        try:
            raw, finish_reason, usage, latency = request_once(
                prompt,
                api_key=api_key,
                base_url=args.base_url,
                model=args.model,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
            )
            title, article = split_title_article(raw)
            return {
                "contId": row["contId"],
                "topic": row["draft"].get("topic", ""),
                "draft": row["draft"],
                "ground_truth": {
                    "title": row.get("title", ""),
                    "content": row.get("content", ""),
                },
                "gpt55_output": {
                    "title": title,
                    "article": article,
                    "raw_output": raw,
                },
                "inference": {
                    "model": args.model,
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                    "latency_seconds": round(latency, 3),
                    "total_latency_seconds": round(time.monotonic() - started, 3),
                    "finish_reason": finish_reason,
                    "attempts": attempt,
                    "usage": usage,
                },
            }
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < args.max_retries:
                delay = min(args.retry_base * (2 ** (attempt - 1)), 60.0)
                time.sleep(delay + random.uniform(0, min(1.0, delay * 0.1)))
    raise RuntimeError(last_error[:1000])


# ── 主流程 ────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Step1: GPT-5.5 distill generation")
    p.add_argument("--input",    type=Path, default=DEFAULT_INPUT)
    p.add_argument("--bench",    type=Path, default=DEFAULT_BENCH)
    p.add_argument("--output",   type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--failures", type=Path, default=DEFAULT_FAILURES)
    p.add_argument("--base-url", default=os.getenv("AIGC_BASE_URL", DEFAULT_BASE_URL))
    p.add_argument("--model",    default="gpt-5.5")
    p.add_argument("--workers",  type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--timeout",  type=float, default=300.0)
    p.add_argument("--max-retries", type=int, default=4)
    p.add_argument("--retry-base",  type=float, default=4.0)
    p.add_argument("--limit",    type=int, default=0)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    api_key = os.getenv(API_KEY_ENV, "").strip()
    if not api_key:
        print(f"ERROR: {API_KEY_ENV} required", file=sys.stderr)
        return 2

    # 加载 benchmark contId 集合（排除）
    bench_ids: set[str] = set()
    with args.bench.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                bench_ids.add(json.loads(line)["metadata"]["contId"])

    # 加载原始数据
    all_rows = load_jsonl(args.input)
    # 过滤：排除 benchmark + 无 draft 的
    candidates = [
        r for r in all_rows
        if r.get("contId") not in bench_ids
        and isinstance(r.get("draft"), dict)
        and r.get("content")
    ]
    if args.limit:
        candidates = candidates[:args.limit]

    done_ids = existing_cont_ids(args.output)
    todo = [r for r in candidates if r["contId"] not in done_ids]

    print(
        f"total={len(all_rows)} candidates={len(candidates)} "
        f"existing={len(done_ids)} todo={len(todo)} workers={args.workers}",
        flush=True,
    )
    if not todo:
        print("Nothing to do.", flush=True)
        return 0

    ok = failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(generate_one, r, args, api_key): r for r in todo}
        for i, future in enumerate(as_completed(futures), 1):
            row = futures[future]
            try:
                result = future.result()
                append_jsonl(args.output, result)
                ok += 1
                chars = len(result["gpt55_output"]["article"])
                print(
                    f"OK {i:04d}/{len(todo):04d} {row['contId']} "
                    f"chars={chars} latency={result['inference']['latency_seconds']:.1f}s",
                    flush=True,
                )
            except Exception as exc:
                failed += 1
                append_jsonl(args.failures, {
                    "contId": row.get("contId"),
                    "error": f"{type(exc).__name__}: {exc}"[:800],
                    "failed_at": datetime.now(timezone.utc).isoformat(),
                })
                print(f"FAIL {i:04d}/{len(todo):04d} {row.get('contId')} {exc}", file=sys.stderr, flush=True)

    print(f"DONE ok={ok} failed={failed} output={args.output}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
