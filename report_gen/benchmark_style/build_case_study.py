#!/usr/bin/env python3
"""生成 case study 文档：挑选 gpt-5.5 表现好但 LoRA v2 表现差的 10 条 case。

输出: benchmark/results/case_study_10.md
每 case 一个 section：
  - 元信息 + 三模型逐维得分表
  - 一行四列对照表（ground truth / base / lora v2 / gpt-5.5）
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = HERE / "results"

BENCH = HERE / "pengpai_shelun_benchmark_100.jsonl"

MODELS = {
    "base": {
        "gen": RESULTS / "Qwen2.5-7B-Instruct_generations.jsonl",
        "jud": RESULTS / "Qwen2.5-7B-Instruct_judgments.jsonl",
        "label": "Qwen2.5-7B Base",
    },
    "lora_v2": {
        "gen": RESULTS / "Qwen2.5-7B-Instruct-pengpai-lora-v2_generations.jsonl",
        "jud": RESULTS / "Qwen2.5-7B-Instruct-pengpai-lora-v2_judgments.jsonl",
        "label": "Qwen2.5-7B LoRA v2",
    },
    "gpt55": {
        "gen": RESULTS / "gpt-5.5_generations.jsonl",
        "jud": RESULTS / "gpt-5.5_judgments.jsonl",
        "label": "GPT-5.5",
    },
}

DIMS = [
    ("D1", "D1_content_coverage"),
    ("D2", "D2_factual_grounding"),
    ("D3", "D3_opening_and_focus"),
    ("D4", "D4_editorial_structure"),
    ("D5", "D5_reasoning_and_evidence"),
    ("D6", "D6_pengpai_register"),
    ("D7", "D7_intra_article_consistency"),
    ("D8", "D8_ending"),
    ("D9", "D9_language_quality"),
]


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def index_by_id(rows: list[dict]) -> dict[str, dict]:
    return {r["benchmark_id"]: r for r in rows if r.get("benchmark_id")}


def md_cell(text: str) -> str:
    """把正文转成 markdown 单元格：换行→<br>，转义竖线。"""
    return text.replace("|", "\\|").replace("\n", "<br>")


def main() -> None:
    bench = index_by_id(load_jsonl(BENCH))
    data = {}
    for key, cfg in MODELS.items():
        data[key] = {
            "gen": index_by_id(load_jsonl(cfg["gen"])),
            "jud": index_by_id(load_jsonl(cfg["jud"])),
        }

    # 计算每条 case 的 gpt55 - lora_v2 分差，要求 gpt55 高分
    rows = []
    for bid in bench:
        if not all(bid in data[k]["jud"] for k in MODELS):
            continue
        s55 = data["gpt55"]["jud"][bid]["judgment"]["final_total"]
        sv2 = data["lora_v2"]["jud"][bid]["judgment"]["final_total"]
        sb = data["base"]["jud"][bid]["judgment"]["final_total"]
        rows.append({
            "bid": bid,
            "s55": s55, "sv2": sv2, "sb": sb,
            "gap": s55 - sv2,
        })

    # 选 gpt55>=90 且差距最大的 10 条
    candidates = sorted(rows, key=lambda r: (-r["gap"], -r["s55"]))
    selected = [r for r in candidates if r["s55"] >= 90][:10]
    if len(selected) < 10:
        selected = candidates[:10]

    print("selected cases:")
    for r in selected:
        print(f"  {r['bid']}: gpt55={r['s55']} lora_v2={r['sv2']} base={r['sb']} gap={r['gap']}")

    lines = []
    w = lines.append
    w("# Case Study：教师模型 vs LoRA v2 差距最大的 10 条样本")
    w("")
    w("> 筛选规则：GPT-5.5 得分 ≥ 90，按（GPT-5.5 总分 − LoRA v2 总分）降序取前 10。")
    w("> 每 case 包含：逐维得分对照表 + 一行四列全文对照（原文 / Base / LoRA v2 / GPT-5.5）。")
    w("")

    # 总览表
    w("## 总览")
    w("")
    w("| # | benchmark_id | 议题 | Base | LoRA v2 | GPT-5.5 | 差距(v2→5.5) |")
    w("|---|--------------|------|:----:|:-------:|:-------:|:------------:|")
    for i, r in enumerate(selected, 1):
        topic = bench[r["bid"]]["input"]["topic"]
        if len(topic) > 28:
            topic = topic[:27] + "…"
        w(f"| {i} | {r['bid']} | {topic} | {r['sb']} | {r['sv2']} | {r['s55']} | **{r['gap']}** |")
    w("")
    w("---")

    for i, r in enumerate(selected, 1):
        bid = r["bid"]
        brow = bench[bid]
        w("")
        w(f"## Case {i}: {bid} — {brow['input']['topic']}")
        w("")
        meta = brow.get("metadata", {})
        w(f"- 主题：{meta.get('theme', '-')} | 发布时间：{meta.get('pubTime', '-')} | 原文长度：{meta.get('content_length', '-')} 字")
        w("")

        # 逐维得分表
        w("### 逐维得分")
        w("")
        header = "| 模型 | 总分 | 评级 | " + " | ".join(d for d, _ in DIMS) + " |"
        sep = "|------|:----:|:----:|" + ":--:|" * len(DIMS)
        w(header)
        w(sep)
        for key in ("base", "lora_v2", "gpt55"):
            j = data[key]["jud"][bid]["judgment"]
            dim_scores = [str(j["dimensions"][full]["score"]) for _, full in DIMS]
            w(f"| {MODELS[key]['label']} | {j['final_total']} | {j['verdict']} | "
              + " | ".join(dim_scores) + " |")
        w("")

        # 一行四列全文对照
        gt_title = brow["reference_output"].get("title", "")
        gt_article = brow["reference_output"]["article"]
        base_out = data["base"]["gen"][bid]["candidate_output"]
        v2_out = data["lora_v2"]["gen"][bid]["candidate_output"]
        g55_out = data["gpt55"]["gen"][bid]["candidate_output"]

        def full_text(out: dict) -> str:
            title = out.get("title") or ""
            article = out.get("article") or ""
            return (f"**{title}**\n\n{article}").strip() if title else article

        w("### 输出对照")
        w("")
        w("| Ground Truth 原文 | Qwen2.5-7B Base | LoRA v2 | GPT-5.5 |")
        w("|---|---|---|---|")
        w("| " + md_cell(full_text({"title": gt_title, "article": gt_article}))
          + " | " + md_cell(full_text(base_out))
          + " | " + md_cell(full_text(v2_out))
          + " | " + md_cell(full_text(g55_out))
          + " |")
        w("")
        w("---")

    out = RESULTS / "case_study_10.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nsaved -> {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
