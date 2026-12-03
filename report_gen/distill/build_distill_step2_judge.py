#!/usr/bin/env python3
"""Step 2: 对 GPT-5.5 生成结果进行双维评估。

评估维度：
  SIM  (0-5) 生成文与 ground truth 原文的论点对齐程度
  D1   (0-5) 输入内容覆盖度
  D2   (0-5) 事实可溯源与无幻觉
  D4   (0-5) 澎湃社论篇章结构
  D6   (0-5) 澎湃语言与语体符合度

输入: distill/distill_generations.jsonl
输出: distill/distill_judgments.jsonl

运行:
    export AIGC_API_KEY='...'
    python distill/build_distill_step2_judge.py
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

import requests

HERE     = Path(__file__).resolve().parent          # report_gen/distill/
ROOT     = HERE.parent                              # report_gen/
DATA_DIR = ROOT / "pengpai_shelun"                  # 所有数据集统一存放目录

DEFAULT_INPUT    = DATA_DIR / "distill_generations.jsonl"
DEFAULT_OUTPUT   = DATA_DIR / "distill_judgments.jsonl"
DEFAULT_FAILURES = DATA_DIR / "distill_judge_failures.jsonl"
DEFAULT_BASE_URL = "https://aigc.sankuai.com/v1/openai/native"
API_KEY_ENV = "AIGC_API_KEY"

WRITE_LOCK   = threading.Lock()
THREAD_LOCAL = threading.local()

# ── Judge Prompt ───────────────────────────────────────────────────────────
#
# 同时完成两件事：
#   A. SIM 评分：生成文与原文的论点对齐程度（不是字面相似，是判断方向和论证路径）
#   B. QUAL 评分：D1/D2/D4/D6 四个关键维度的生成质量
#
JUDGE_PROMPT_TEMPLATE = """\
你是一名资深中文新闻评论编辑。你的任务是对 GPT-5.5 基于结构化草稿生成的澎湃社论进行双维评估。

====== 输入材料 ======

【结构化写作草稿】（GPT-5.5 的唯一事实来源，不含原文信息）
{DRAFT_JSON}

【GPT-5.5 生成的社论】
{GENERATED_ARTICLE}

【澎湃原文社论】（仅用于对比论点方向，不作为事实授权来源）
{GROUND_TRUTH_ARTICLE}

====== 评估任务 ======

请独立完成以下两个维度的评估，严格按照评分标准给出整数分（0-5），并附简短的文本证据。

---

## 维度 A：论点对齐度 SIM（0-5）

评估 GPT-5.5 生成的社论与澎湃原文在**论点方向和论证路径**上的对齐程度。
注意：这不是字面相似度，而是"从相同草稿出发，两篇文章是否得出了相似的核心判断、论证顺序和建议方向"。

评分标准：
- 5分：核心判断、主要论点顺序、建议方向与原文高度一致；措辞和例证可不同
- 4分：主要论点对齐，仅有1处次要论点缺失或顺序差异
- 3分：核心判断相同但论证路径差异明显，或建议方向部分偏离
- 2分：议题相同但论点方向有实质分歧，或原文关键转折/深化完全缺失
- 1分：仅有话题表面相关，内容基本独立发挥
- 0分：与原文议题或立场完全相反

---

## 维度 B：生成质量（D1/D2/D4/D6，各 0-5）

草稿是候选文唯一的事实授权来源。原文只用于理解合理的论证深度和澎湃语体，不授权候选文使用草稿中没有的事实。

**D1 输入内容覆盖度**（各section核心事实是否完整保留）
- 5=全部section核心事实完整保留，无实质遗漏；4=仅漏一项次要限定；3=漏数项次要或一项关键点；2=漏多项关键内容；1=只用少量零散输入；0=基本无关

**D2 事实可溯源与无幻觉**（数字/机构/政策/案例是否均受草稿支持）
- 5=所有具体事实均受draft支持，只增加连接语或明确的合理判断；4=一处低风险非关键未授权细节；3=一处明显或数处轻微未授权事实但未篡改关键事实；2=多项显著新增或一项严重错误；1=广泛编造；0=主要事实框架虚构

**D4 澎湃社论篇章结构**（事件→问题→分析→深化→建议层层推进）
- 5=各层级推进清晰，由个案上升到公共价值；4=主链完整，仅一处过渡略硬；3=具备基本框架但分析层次少；2=以事实罗列为主，缺失原因/建议两项以上；1=接近新闻摘要，缺少论证链；0=结构破碎

**D6 澎湃语言与语体符合度**（具体/克制/理性/无公文腔）
- 5=具体清晰理性，立场克制，无官腔；4=整体高度符合，少量模板句；3=像合格时评但澎湃辨识度有限；2=通稿/公文/申论腔明显；1=语体严重不符；0=不是中文社论

---

## 输出格式

只输出以下 JSON，不要添加任何其他文字：

```json
{{
  "sim_score": <0-5整数>,
  "sim_evidence": "<1-2句，指出生成文与原文论点的最关键对齐/分歧点>",
  "D1": <0-5整数>,
  "D1_evidence": "<1句证据>",
  "D2": <0-5整数>,
  "D2_evidence": "<1句证据，若有幻觉请具体指出>",
  "D4": <0-5整数>,
  "D4_evidence": "<1句证据>",
  "D6": <0-5整数>,
  "D6_evidence": "<1句证据>"
}}
```
"""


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
    return {r["contId"] for r in load_jsonl(path) if r.get("contId")}


def strip_json_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        end = -1 if lines[-1].strip() == "```" else len(lines)
        text = "\n".join(lines[1:end]).strip()
    return text


def build_judge_prompt(row: dict) -> str:
    draft_json = json.dumps(row["draft"], ensure_ascii=False, indent=2)
    gen = row["gpt55_output"]
    generated_article = "\n".join(
        p for p in [gen.get("title") or "", gen.get("article") or ""] if p
    )
    gt = row["ground_truth"]
    ground_truth_article = "\n".join(
        p for p in [gt.get("title") or "", gt.get("content") or ""] if p
    )
    return JUDGE_PROMPT_TEMPLATE.format(
        DRAFT_JSON=draft_json,
        GENERATED_ARTICLE=generated_article,
        GROUND_TRUTH_ARTICLE=ground_truth_article,
    )


def parse_judgment(raw: str) -> dict:
    obj = json.loads(strip_json_fence(raw))
    required = ("sim_score", "D1", "D2", "D4", "D6")
    for key in required:
        val = obj.get(key)
        if isinstance(val, float) and val.is_integer():
            val = int(val)
        if not isinstance(val, int) or not (0 <= val <= 5):
            raise ValueError(f"invalid {key}: {val!r}")
        obj[key] = val
    return obj


# ── 单条请求 ──────────────────────────────────────────────────────────────

def judge_one(row: dict, args: argparse.Namespace, api_key: str) -> dict:
    prompt = build_judge_prompt(row)
    last_error = ""
    started = time.monotonic()
    for attempt in range(1, args.max_retries + 1):
        try:
            payload = {
                "model": args.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": args.max_tokens,
            }
            t0 = time.monotonic()
            resp = get_session().post(
                endpoint(args.base_url),
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=args.timeout,
            )
            latency = time.monotonic() - t0
            if resp.status_code >= 400:
                raise requests.HTTPError(f"HTTP {resp.status_code}: {resp.text[:400]}")
            rj = resp.json()
            raw = rj["choices"][0]["message"]["content"].strip()
            finish_reason = rj["choices"][0].get("finish_reason")
            usage = rj.get("usage", {})
            judgment = parse_judgment(raw)
            return {
                "contId": row["contId"],
                "topic": row.get("topic", ""),
                "judgment": judgment,
                "judge_inference": {
                    "model": args.model,
                    "judged_at": datetime.now(timezone.utc).isoformat(),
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
    p = argparse.ArgumentParser(description="Step2: distill judge")
    p.add_argument("--input",    type=Path, default=DEFAULT_INPUT)
    p.add_argument("--output",   type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--failures", type=Path, default=DEFAULT_FAILURES)
    p.add_argument("--base-url", default=os.getenv("AIGC_BASE_URL", DEFAULT_BASE_URL))
    p.add_argument("--model",    default="gpt-5.5")
    p.add_argument("--workers",  type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=2000)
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

    all_rows = load_jsonl(args.input)
    if args.limit:
        all_rows = all_rows[:args.limit]

    done_ids = existing_cont_ids(args.output)
    todo = [r for r in all_rows if r.get("contId") not in done_ids]

    print(
        f"total={len(all_rows)} existing={len(done_ids)} todo={len(todo)} workers={args.workers}",
        flush=True,
    )
    if not todo:
        print("Nothing to do.", flush=True)
        return 0

    ok = failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(judge_one, r, args, api_key): r for r in todo}
        for i, future in enumerate(as_completed(futures), 1):
            row = futures[future]
            try:
                result = future.result()
                append_jsonl(args.output, result)
                ok += 1
                j = result["judgment"]
                print(
                    f"OK {i:04d}/{len(todo):04d} {row['contId']} "
                    f"sim={j['sim_score']} D1={j['D1']} D2={j['D2']} D4={j['D4']} D6={j['D6']}",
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

    print(f"DONE ok={ok} failed={failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
