#!/usr/bin/env python3
"""Step 3: 过滤 + 构造最终 SFT 数据集。

过滤规则（同时满足）:
  sim_score >= 4   论点与原文高度对齐
  D1        >= 4   内容覆盖完整
  D2        >= 3   无明显幻觉
  D4        >= 3   结构合格
  D6        >= 3   语体符合
  正文字数  >= 600

输出: distill/pengpai_distill_sft.json（LlamaFactory alpaca 格式）
      distill/distill_filter_stats.json（过滤统计）

运行:
    python distill/build_distill_step3_filter.py
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

HERE     = Path(__file__).resolve().parent          # report_gen/distill/
ROOT     = HERE.parent                              # report_gen/
DATA_DIR = ROOT / "pengpai_shelun"                  # 所有数据集统一存放目录

DEFAULT_GENERATIONS  = DATA_DIR / "distill_generations.jsonl"
DEFAULT_JUDGMENTS    = DATA_DIR / "distill_judgments.jsonl"
DEFAULT_OUTPUT_SFT   = DATA_DIR / "pengpai_distill_sft.json"
DEFAULT_OUTPUT_STATS = DATA_DIR / "distill_filter_stats.json"

INSTRUCTION = (
    "你是澎湃新闻社论编辑。请严格依据下面的无风格结构化写作草稿，"
    "在不遗漏、不虚构关键事实的前提下，"
    "写成一篇结构完整、论证清晰、语气克制且具有澎湃社论风格的文章；"
    "只输出标题和正文。"
)

# 过滤阈值（可通过参数覆盖）
DEFAULT_SIM_MIN = 4
DEFAULT_D1_MIN  = 4
DEFAULT_D2_MIN  = 3
DEFAULT_D4_MIN  = 3
DEFAULT_D6_MIN  = 3
DEFAULT_CHARS_MIN = 600


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Step3: filter and build SFT dataset")
    p.add_argument("--generations", type=Path, default=DEFAULT_GENERATIONS)
    p.add_argument("--judgments",   type=Path, default=DEFAULT_JUDGMENTS)
    p.add_argument("--output-sft",  type=Path, default=DEFAULT_OUTPUT_SFT)
    p.add_argument("--output-stats",type=Path, default=DEFAULT_OUTPUT_STATS)
    p.add_argument("--sim-min",   type=int, default=DEFAULT_SIM_MIN)
    p.add_argument("--d1-min",    type=int, default=DEFAULT_D1_MIN)
    p.add_argument("--d2-min",    type=int, default=DEFAULT_D2_MIN)
    p.add_argument("--d4-min",    type=int, default=DEFAULT_D4_MIN)
    p.add_argument("--d6-min",    type=int, default=DEFAULT_D6_MIN)
    p.add_argument("--chars-min", type=int, default=DEFAULT_CHARS_MIN)
    return p.parse_args()


def main() -> int:
    args = parse_args()

    # 加载并按 contId 索引
    gens  = {r["contId"]: r for r in load_jsonl(args.generations) if r.get("contId")}
    judges = {r["contId"]: r for r in load_jsonl(args.judgments)   if r.get("contId")}

    common_ids = sorted(set(gens) & set(judges))
    print(f"generations={len(gens)} judgments={len(judges)} overlap={len(common_ids)}")

    # 过滤统计
    reject_reasons: Counter = Counter()
    passed = []

    for cid in common_ids:
        gen = gens[cid]
        jud = judges[cid]["judgment"]
        article = gen["gpt55_output"].get("article", "")
        char_count = len(article)

        reasons = []
        if jud.get("sim_score", 0) < args.sim_min:
            reasons.append(f"sim<{args.sim_min}")
        if jud.get("D1", 0) < args.d1_min:
            reasons.append(f"D1<{args.d1_min}")
        if jud.get("D2", 0) < args.d2_min:
            reasons.append(f"D2<{args.d2_min}")
        if jud.get("D4", 0) < args.d4_min:
            reasons.append(f"D4<{args.d4_min}")
        if jud.get("D6", 0) < args.d6_min:
            reasons.append(f"D6<{args.d6_min}")
        if char_count < args.chars_min:
            reasons.append(f"chars<{args.chars_min}")

        if reasons:
            for r in reasons:
                reject_reasons[r] += 1
        else:
            passed.append((gen, jud))

    print(f"passed={len(passed)}/{len(common_ids)} ({len(passed)/max(1,len(common_ids))*100:.1f}%)")
    print("reject breakdown:", dict(reject_reasons.most_common()))

    # 构造 alpaca 格式 SFT 数据
    sft_samples = []
    article_lens = []
    sim_scores   = []
    d1_scores, d2_scores, d4_scores, d6_scores = [], [], [], []

    for gen, jud in passed:
        draft_json = json.dumps(gen["draft"], ensure_ascii=False, indent=2)
        inp = f"【无风格结构化写作草稿】\n{draft_json}"

        title   = gen["gpt55_output"].get("title") or ""
        article = gen["gpt55_output"].get("article", "")
        output  = f"{title}\n{article}".strip() if title else article

        sft_samples.append({
            "instruction": INSTRUCTION,
            "input":       inp,
            "output":      output,
        })
        article_lens.append(len(article))
        sim_scores.append(jud["sim_score"])
        d1_scores.append(jud["D1"])
        d2_scores.append(jud["D2"])
        d4_scores.append(jud["D4"])
        d6_scores.append(jud["D6"])

    # 保存 SFT 数据
    args.output_sft.parent.mkdir(parents=True, exist_ok=True)
    with args.output_sft.open("w", encoding="utf-8") as f:
        json.dump(sft_samples, f, ensure_ascii=False, indent=2)
    print(f"SFT dataset saved -> {args.output_sft} ({len(sft_samples)} samples)")

    # 统计报告
    def dist(scores):
        return dict(sorted(Counter(scores).items()))

    stats = {
        "total_candidates": len(common_ids),
        "passed": len(passed),
        "pass_rate": round(len(passed) / max(1, len(common_ids)), 4),
        "filter_thresholds": {
            "sim_min": args.sim_min, "D1_min": args.d1_min,
            "D2_min": args.d2_min,  "D4_min": args.d4_min,
            "D6_min": args.d6_min,  "chars_min": args.chars_min,
        },
        "reject_reasons": dict(reject_reasons.most_common()),
        "passed_article_chars": {
            "mean": round(statistics.mean(article_lens), 1),
            "min":  min(article_lens),
            "max":  max(article_lens),
        } if article_lens else {},
        "passed_score_stats": {
            "sim_score": {"mean": round(statistics.mean(sim_scores), 3), "dist": dist(sim_scores)},
            "D1": {"mean": round(statistics.mean(d1_scores), 3), "dist": dist(d1_scores)},
            "D2": {"mean": round(statistics.mean(d2_scores), 3), "dist": dist(d2_scores)},
            "D4": {"mean": round(statistics.mean(d4_scores), 3), "dist": dist(d4_scores)},
            "D6": {"mean": round(statistics.mean(d6_scores), 3), "dist": dist(d6_scores)},
        } if sim_scores else {},
    }
    with args.output_stats.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"Stats saved -> {args.output_stats}")

    # 控制台摘要
    if sim_scores:
        print(f"\n=== Passed Sample Stats ===")
        print(f"  article chars: mean={stats['passed_article_chars']['mean']:.0f} "
              f"min={stats['passed_article_chars']['min']} max={stats['passed_article_chars']['max']}")
        for dim in ("sim_score", "D1", "D2", "D4", "D6"):
            s = stats["passed_score_stats"][dim]
            print(f"  {dim}: mean={s['mean']} dist={s['dist']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
