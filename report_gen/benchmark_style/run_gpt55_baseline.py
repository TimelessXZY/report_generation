#!/usr/bin/env python3
"""Run GPT-5.5 as the style-controller baseline on the 100-item benchmark.

Only ``instruction`` and ``input`` are sent to the model.  The reference output
is copied into the result file for later offline judging, but is never included
in the API request.

Authentication is intentionally not stored in source code:

    export AIGC_API_KEY='...'
    python benchmark/run_gpt55_baseline.py

The output is crash-safe and resumable. Successful rows are appended as soon as
they finish, then sorted into benchmark order when the run completes.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests


HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE / "pengpai_shelun_benchmark_100.jsonl"
DEFAULT_OUTPUT = HERE / "results" / "gpt-5.5_generations.jsonl"
DEFAULT_FAILURES = HERE / "results" / "gpt-5.5_inference_failures.jsonl"
DEFAULT_BASE_URL = "https://aigc.sankuai.com/v1/openai/native"
DEFAULT_MODEL = "gpt-5.5"
API_KEY_ENV = "AIGC_API_KEY"

THREAD_LOCAL = threading.local()
WRITE_LOCK = threading.Lock()


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_no}: {exc}") from exc
    return rows


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with WRITE_LOCK, path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        f.flush()


def get_session() -> requests.Session:
    session = getattr(THREAD_LOCAL, "session", None)
    if session is None:
        session = requests.Session()
        THREAD_LOCAL.session = session
    return session


def endpoint(base_url: str) -> str:
    base = base_url.rstrip("/")
    return base if base.endswith("/chat/completions") else base + "/chat/completions"


def build_user_prompt(row: dict) -> str:
    """Construct the exact model-visible benchmark input."""
    instruction = row["instruction"].strip()
    draft_json = json.dumps(row["input"], ensure_ascii=False, indent=2)
    return f"{instruction}\n\n【无风格结构化写作草稿】\n{draft_json}"


def extract_message(response_json: dict) -> tuple[str, str | None, dict]:
    try:
        choice = response_json["choices"][0]
        content = choice["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("response lacks choices[0].message.content") from exc
    if not isinstance(content, str) or not content.strip():
        raise ValueError("model returned empty content")
    usage = response_json.get("usage")
    return content.strip(), choice.get("finish_reason"), usage if isinstance(usage, dict) else {}


def strip_markdown_wrapper(text: str) -> str:
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3:
            text = "\n".join(lines[1:-1]).strip()
    return text


def split_title_article(raw: str) -> tuple[str | None, str]:
    """Best-effort parsing; raw_output always remains the authoritative output."""
    text = strip_markdown_wrapper(raw)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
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
        article = "\n".join(lines[1:]).strip()
        return first, article
    return None, text


def request_once(
    row: dict,
    *,
    api_key: str,
    base_url: str,
    model: str,
    max_tokens: int,
    timeout: float,
) -> tuple[str, str | None, dict]:
    prompt = build_user_prompt(row)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        # The internal gateway used by this project has been verified with
        # max_tokens. Do not set temperature: GPT-5 family deployments may only
        # accept their default sampling value.
        "max_tokens": max_tokens,
    }
    response = get_session().post(
        endpoint(base_url),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=timeout,
    )
    if response.status_code >= 400:
        body = response.text.replace("\n", " ")[:500]
        raise requests.HTTPError(f"HTTP {response.status_code}: {body}", response=response)
    try:
        response_json = response.json()
    except requests.JSONDecodeError as exc:
        raise ValueError(f"non-JSON response: {response.text[:300]!r}") from exc
    return extract_message(response_json)


def infer_one(row: dict, args: argparse.Namespace, api_key: str) -> dict:
    started = time.monotonic()
    last_error = ""
    for attempt in range(1, args.max_retries + 1):
        try:
            raw, finish_reason, usage = request_once(
                row,
                api_key=api_key,
                base_url=args.base_url,
                model=args.model,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
            )
            title, article = split_title_article(raw)
            if len(re.findall(r"[\u4e00-\u9fff]", article)) < args.min_chinese_chars:
                raise ValueError(
                    f"candidate article shorter than {args.min_chinese_chars} Chinese characters"
                )
            return {
                "benchmark_id": row["benchmark_id"],
                "model": args.model,
                "instruction": row["instruction"],
                "input": row["input"],
                "candidate_output": {
                    "title": title,
                    "article": article,
                    "raw_output": raw,
                },
                "reference_output": row["reference_output"],
                "metadata": row.get("metadata", {}),
                "inference": {
                    "attempts": attempt,
                    "latency_seconds": round(time.monotonic() - started, 3),
                    "finish_reason": finish_reason,
                    "usage": usage,
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                    "base_url": args.base_url,
                    "max_tokens": args.max_tokens,
                },
            }
        except Exception as exc:  # each task must survive individual API failures
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < args.max_retries:
                delay = min(args.retry_base * (2 ** (attempt - 1)), 60.0)
                time.sleep(delay + random.uniform(0.0, min(1.0, delay * 0.1)))
    raise RuntimeError(last_error[:1000])


def existing_successes(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    rows = load_jsonl(path)
    # If an interrupted/manual run produced duplicates, the latest valid row wins.
    return {row["benchmark_id"]: row for row in rows if row.get("benchmark_id")}


def canonicalize_output(path: Path, benchmark_order: dict[str, int]) -> None:
    rows = list(existing_successes(path).values())
    rows.sort(key=lambda row: benchmark_order.get(row["benchmark_id"], 10**9))
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def validate_benchmark(rows: list[dict]) -> None:
    ids = [row.get("benchmark_id") for row in rows]
    if any(not item for item in ids) or len(ids) != len(set(ids)):
        raise ValueError("benchmark_id is missing or duplicated")
    required = ("instruction", "input", "reference_output")
    for row in rows:
        missing = [key for key in required if key not in row]
        if missing:
            raise ValueError(f"{row.get('benchmark_id')}: missing {missing}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run GPT-5.5 style-controller baseline")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--failures", type=Path, default=DEFAULT_FAILURES)
    parser.add_argument("--base-url", default=os.getenv("AIGC_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--retry-base", type=float, default=4.0)
    parser.add_argument("--min-chinese-chars", type=int, default=300)
    parser.add_argument("--start", type=int, default=0, help="start offset before --limit")
    parser.add_argument("--limit", type=int, default=0, help="0 means all remaining rows")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    api_key = os.getenv(API_KEY_ENV, "").strip()
    if not api_key:
        print(
            f"ERROR: environment variable {API_KEY_ENV} is required; the key is not stored in source code",
            file=sys.stderr,
        )
        return 2
    if args.workers < 1 or args.max_retries < 1 or args.max_tokens < 1:
        raise ValueError("workers, max-retries and max-tokens must be positive")

    all_rows = load_jsonl(args.input)
    validate_benchmark(all_rows)
    benchmark_order = {row["benchmark_id"]: i for i, row in enumerate(all_rows)}
    selected = all_rows[args.start :]
    if args.limit:
        selected = selected[: args.limit]

    done = existing_successes(args.output)
    todo = [row for row in selected if row["benchmark_id"] not in done]
    print(
        f"model={args.model} selected={len(selected)} existing={len(done)} "
        f"todo={len(todo)} workers={args.workers} output={args.output}",
        flush=True,
    )
    if not todo:
        canonicalize_output(args.output, benchmark_order)
        return 0

    ok = 0
    failed = 0
    run_started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(infer_one, row, args, api_key): row for row in todo}
        for completed, future in enumerate(as_completed(futures), 1):
            row = futures[future]
            try:
                result = future.result()
                append_jsonl(args.output, result)
                ok += 1
                article_len = len(result["candidate_output"]["article"])
                latency = result["inference"]["latency_seconds"]
                print(
                    f"OK {completed:03d}/{len(todo):03d} {row['benchmark_id']} "
                    f"chars={article_len} latency={latency:.1f}s",
                    flush=True,
                )
            except Exception as exc:
                failed += 1
                failure = {
                    "benchmark_id": row["benchmark_id"],
                    "model": args.model,
                    "error": f"{type(exc).__name__}: {exc}"[:1200],
                    "failed_at": datetime.now(timezone.utc).isoformat(),
                }
                append_jsonl(args.failures, failure)
                print(
                    f"FAIL {completed:03d}/{len(todo):03d} {row['benchmark_id']} {failure['error']}",
                    file=sys.stderr,
                    flush=True,
                )

    canonicalize_output(args.output, benchmark_order)
    elapsed = time.monotonic() - run_started
    total_now = len(existing_successes(args.output))
    print(
        f"DONE new_ok={ok} new_failed={failed} total_success={total_now}/{len(all_rows)} "
        f"elapsed={elapsed:.1f}s",
        flush=True,
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
