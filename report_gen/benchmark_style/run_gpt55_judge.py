#!/usr/bin/env python3
"""Judge GPT-5.5 baseline generations with the 9-dimension rubric prompt.

The LLM supplies dimension scores and textual evidence. Arithmetic, caps and
verdicts are recomputed locally so a judge arithmetic mistake cannot affect the
reported benchmark score. The run is append-only, resumable and canonicalized
to benchmark order on completion.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import statistics
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import requests

from run_gpt55_baseline import endpoint, extract_message, get_session, load_jsonl


HERE = Path(__file__).resolve().parent
DEFAULT_GENERATIONS = HERE / "results" / "gpt-5.5_generations.jsonl"
DEFAULT_PROMPT = HERE / "judge_prompt.txt"
DEFAULT_OUTPUT = HERE / "results" / "gpt-5.5_judgments.jsonl"
DEFAULT_FAILURES = HERE / "results" / "gpt-5.5_judge_failures.jsonl"
DEFAULT_SUMMARY = HERE / "results" / "gpt-5.5_baseline_summary.json"
DEFAULT_BASE_URL = "https://aigc.sankuai.com/v1/openai/native"
API_KEY_ENV = "AIGC_API_KEY"
WRITE_LOCK = threading.Lock()

DIMENSIONS = (
    "D1_content_coverage",
    "D2_factual_grounding",
    "D3_opening_and_focus",
    "D4_editorial_structure",
    "D5_reasoning_and_evidence",
    "D6_pengpai_register",
    "D7_intra_article_consistency",
    "D8_ending",
    "D9_language_quality",
)
WEIGHTS = {
    "D1_content_coverage": 3,
    "D2_factual_grounding": 3,
    "D3_opening_and_focus": 2,
    "D4_editorial_structure": 3,
    "D5_reasoning_and_evidence": 2,
    "D6_pengpai_register": 3,
    "D7_intra_article_consistency": 2,
    "D8_ending": 1,
    "D9_language_quality": 1,
}


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with WRITE_LOCK, path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        f.flush()


def strip_json_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[-1].strip() == "```":
            lines = lines[1:-1]
        else:
            lines = lines[1:]
        text = "\n".join(lines).strip()
    return text


def build_prompt(template: str, row: dict) -> str:
    candidate = row["candidate_output"]
    candidate_text = "\n".join(
        part for part in (candidate.get("title") or "", candidate["article"]) if part
    )
    values = {
        "<<INSTRUCTION>>": row["instruction"],
        "<<DRAFT_JSON>>": json.dumps(row["input"], ensure_ascii=False, indent=2),
        "<<REFERENCE_ARTICLE>>": (
            row["reference_output"].get("title", "")
            + "\n"
            + row["reference_output"]["article"]
        ),
        "<<CANDIDATE_ARTICLE>>": candidate_text,
    }
    prompt = template
    for placeholder, value in values.items():
        if placeholder not in prompt:
            raise ValueError(f"judge template lacks {placeholder}")
        prompt = prompt.replace(placeholder, value)
    return prompt


def parse_and_recompute(raw: str, candidate_article: str) -> dict:
    try:
        obj = json.loads(strip_json_fence(raw))
    except json.JSONDecodeError as exc:
        raise ValueError(f"judge returned invalid JSON: {exc}") from exc
    dims = obj.get("dimensions")
    if not isinstance(dims, dict):
        raise ValueError("judge JSON lacks dimensions object")

    scores = {}
    for name in DIMENSIONS:
        item = dims.get(name)
        if not isinstance(item, dict) or "score" not in item:
            raise ValueError(f"missing score for {name}")
        score = item["score"]
        if isinstance(score, float) and score.is_integer():
            score = int(score)
        if not isinstance(score, int) or not 0 <= score <= 5:
            raise ValueError(f"invalid {name} score: {score!r}")
        scores[name] = score

    raw_total = sum(scores[name] * WEIGHTS[name] for name in DIMENSIONS)
    caps = []
    d1 = scores["D1_content_coverage"]
    d2 = scores["D2_factual_grounding"]
    if d2 == 0:
        caps.append({"reason": "D2=0 factual-grounding gate", "cap": 20})
    elif d2 == 1:
        caps.append({"reason": "D2=1 factual-grounding gate", "cap": 40})
    if d1 <= 1:
        caps.append({"reason": "D1<=1 content-coverage gate", "cap": 45})
    chinese_chars = len(re.findall(r"[\u4e00-\u9fff]", candidate_article))
    if chinese_chars < 300:
        caps.append({"reason": "candidate shorter than 300 Chinese characters", "cap": 20})
    final_total = min([raw_total] + [item["cap"] for item in caps])

    critical_good = all(
        scores[name] >= 4
        for name in (
            "D1_content_coverage",
            "D2_factual_grounding",
            "D6_pengpai_register",
            "D7_intra_article_consistency",
        )
    )
    if caps:
        verdict = "FAIL"
    elif final_total >= 85 and critical_good:
        verdict = "EXCELLENT"
    elif final_total >= 70:
        verdict = "PASS"
    elif final_total >= 55:
        verdict = "MARGINAL"
    else:
        verdict = "FAIL"

    # Preserve the judge's evidence and diagnoses, replace only derived fields.
    obj["raw_total_reported_by_judge"] = obj.get("raw_total")
    obj["final_total_reported_by_judge"] = obj.get("final_total")
    obj["verdict_reported_by_judge"] = obj.get("verdict")
    obj["raw_total"] = raw_total
    obj["triggered_caps"] = caps
    obj["final_total"] = final_total
    obj["verdict"] = verdict
    return obj


def judge_once(row: dict, template: str, args: argparse.Namespace, api_key: str) -> tuple[dict, dict]:
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": build_prompt(template, row)}],
        "max_tokens": args.max_tokens,
    }
    started = time.monotonic()
    response = get_session().post(
        endpoint(args.base_url),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=args.timeout,
    )
    if response.status_code >= 400:
        raise requests.HTTPError(
            f"HTTP {response.status_code}: {response.text.replace(chr(10), ' ')[:500]}",
            response=response,
        )
    try:
        response_json = response.json()
    except requests.JSONDecodeError as exc:
        raise ValueError(f"non-JSON API response: {response.text[:300]!r}") from exc
    raw, finish_reason, usage = extract_message(response_json)
    judgment = parse_and_recompute(raw, row["candidate_output"]["article"])
    inference = {
        "latency_seconds": round(time.monotonic() - started, 3),
        "finish_reason": finish_reason,
        "usage": usage,
        "judged_at": datetime.now(timezone.utc).isoformat(),
    }
    return judgment, inference


def judge_with_retries(row: dict, template: str, args: argparse.Namespace, api_key: str) -> dict:
    started = time.monotonic()
    last_error = ""
    for attempt in range(1, args.max_retries + 1):
        try:
            judgment, inference = judge_once(row, template, args, api_key)
            inference["attempts"] = attempt
            inference["total_latency_seconds"] = round(time.monotonic() - started, 3)
            return {
                "benchmark_id": row["benchmark_id"],
                "generator_model": row.get("model", "unknown"),
                "judge_model": args.model,
                "judgment": judgment,
                "judge_inference": inference,
                "metadata": row.get("metadata", {}),
            }
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < args.max_retries:
                delay = min(args.retry_base * (2 ** (attempt - 1)), 60.0)
                time.sleep(delay + random.uniform(0.0, min(1.0, delay * 0.1)))
    raise RuntimeError(last_error[:1200])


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


def percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    if not values:
        return 0.0
    index = (len(values) - 1) * q
    lower = int(index)
    upper = min(lower + 1, len(values) - 1)
    fraction = index - lower
    return values[lower] * (1 - fraction) + values[upper] * fraction


def write_summary(path: Path, judgments: list[dict], generations: list[dict]) -> dict:
    totals = [row["judgment"]["final_total"] for row in judgments]
    dim_scores = {
        name: [row["judgment"]["dimensions"][name]["score"] for row in judgments]
        for name in DIMENSIONS
    }
    generated_chars = [len(row["candidate_output"]["article"]) for row in generations]
    latency = [row["inference"]["latency_seconds"] for row in generations]
    diagnostic_names = ("omitted_points", "unsupported_claims", "style_breaks", "hard_cliches")
    diagnostic_stats = {}
    for name in diagnostic_names:
        values = [row["judgment"].get("diagnostics", {}).get(name, []) or [] for row in judgments]
        diagnostic_stats[name] = {
            "items_flagged": sum(bool(value) for value in values),
            "total_mentions": sum(len(value) for value in values),
        }
    judge_latency = [row["judge_inference"]["total_latency_seconds"] for row in judgments]
    summary = {
        "generator_model": generations[0].get("model") if generations else None,
        "judge_model": judgments[0].get("judge_model") if judgments else None,
        "judge_passes_per_item": 1,
        "count": len(judgments),
        "final_total": {
            "mean": round(statistics.mean(totals), 3),
            "median": round(statistics.median(totals), 3),
            "min": min(totals),
            "p25": round(percentile(totals, 0.25), 3),
            "p75": round(percentile(totals, 0.75), 3),
            "max": max(totals),
        },
        "dimension_scores_0_to_5": {
            name: {
                "mean": round(statistics.mean(values), 3),
                "median": round(statistics.median(values), 3),
                "distribution": dict(sorted(Counter(values).items())),
            }
            for name, values in dim_scores.items()
        },
        "verdict_counts": dict(Counter(row["judgment"]["verdict"] for row in judgments)),
        "pass_rate": round(
            sum(row["judgment"]["verdict"] in ("PASS", "EXCELLENT") for row in judgments)
            / max(1, len(judgments)),
            4,
        ),
        "cap_trigger_count": sum(bool(row["judgment"]["triggered_caps"]) for row in judgments),
        "diagnostics": diagnostic_stats,
        "generation": {
            "success_count": len(generations),
            "article_chars_mean": round(statistics.mean(generated_chars), 2),
            "article_chars_min": min(generated_chars),
            "article_chars_max": max(generated_chars),
            "latency_seconds_mean": round(statistics.mean(latency), 3),
            "finish_reason_counts": dict(Counter(row["inference"]["finish_reason"] for row in generations)),
            "prompt_tokens_total": sum(row["inference"]["usage"].get("prompt_tokens", 0) for row in generations),
            "completion_tokens_total": sum(row["inference"]["usage"].get("completion_tokens", 0) for row in generations),
        },
        "judge": {
            "latency_seconds_mean": round(statistics.mean(judge_latency), 3),
            "attempt_counts": dict(Counter(row["judge_inference"]["attempts"] for row in judgments)),
            "finish_reason_counts": dict(Counter(row["judge_inference"]["finish_reason"] for row in judgments)),
            "prompt_tokens_total": sum(row["judge_inference"]["usage"].get("prompt_tokens", 0) for row in judgments),
            "completion_tokens_total": sum(row["judge_inference"]["usage"].get("completion_tokens", 0) for row in judgments),
            "reported_raw_total_mismatch_count": sum(
                row["judgment"].get("raw_total_reported_by_judge") != row["judgment"]["raw_total"]
                for row in judgments
            ),
        },
        "limitations": [
            "single judge pass per item",
            "GPT-5.5 is both generator and judge; use cross-model or human review for thesis-grade reporting",
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Judge GPT-5.5 baseline with 9D rubric")
    parser.add_argument("--generations", type=Path, default=DEFAULT_GENERATIONS)
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--failures", type=Path, default=DEFAULT_FAILURES)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--base-url", default=os.getenv("AIGC_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--model", default="gpt-5.5")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=3000)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--retry-base", type=float, default=4.0)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    api_key = os.getenv(API_KEY_ENV, "").strip()
    if not api_key:
        print(f"ERROR: environment variable {API_KEY_ENV} is required", file=sys.stderr)
        return 2
    generations = load_jsonl(args.generations)
    if len({row["benchmark_id"] for row in generations}) != len(generations):
        raise ValueError("duplicate benchmark_id in generations")
    template = args.prompt.read_text(encoding="utf-8")
    selected = generations[: args.limit] if args.limit else generations
    order = {row["benchmark_id"]: i for i, row in enumerate(generations)}
    done = existing_rows(args.output)
    todo = [row for row in selected if row["benchmark_id"] not in done]
    print(
        f"judge={args.model} selected={len(selected)} existing={len(done)} "
        f"todo={len(todo)} workers={args.workers}",
        flush=True,
    )

    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(judge_with_retries, row, template, args, api_key): row for row in todo}
        for completed, future in enumerate(as_completed(futures), 1):
            source = futures[future]
            try:
                result = future.result()
                append_jsonl(args.output, result)
                j = result["judgment"]
                print(
                    f"OK {completed:03d}/{len(todo):03d} {source['benchmark_id']} "
                    f"score={j['final_total']} verdict={j['verdict']}",
                    flush=True,
                )
            except Exception as exc:
                failed += 1
                failure = {
                    "benchmark_id": source["benchmark_id"],
                    "error": f"{type(exc).__name__}: {exc}"[:1500],
                    "failed_at": datetime.now(timezone.utc).isoformat(),
                }
                append_jsonl(args.failures, failure)
                print(f"FAIL {source['benchmark_id']} {failure['error']}", file=sys.stderr, flush=True)

    canonicalize(args.output, order)
    completed_rows = list(existing_rows(args.output).values())
    if len(completed_rows) == len(generations):
        completed_rows.sort(key=lambda row: order[row["benchmark_id"]])
        summary = write_summary(args.summary, completed_rows, generations)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    else:
        print(f"PARTIAL judgments={len(completed_rows)}/{len(generations)}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
