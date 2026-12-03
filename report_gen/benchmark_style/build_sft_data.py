#!/usr/bin/env python3
"""构建澎湃社论 LoRA SFT 数据集。

输入: pengpai_shelun_with_draft.jsonl（1200 条，含 draft 字段）
输出: pengpai_shelun_sft_draft.json（alpaca 格式，排除 benchmark 100 条）

instruction 与 benchmark 完全一致，使用结构化草稿作为 input，
reference article（含标题）作为 output。
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DRAFT_DATA = HERE.parent / "pengpai_shelun" / "pengpai_shelun_with_draft.jsonl"
BENCHMARK = HERE / "pengpai_shelun_benchmark_100.jsonl"
OUTPUT = HERE / "pengpai_shelun_sft_draft.json"

INSTRUCTION = (
    "你是澎湃新闻社论编辑。请严格依据下面的无风格结构化写作草稿，"
    "在不遗漏、不虚构关键事实的前提下，"
    "写成一篇结构完整、论证清晰、语气克制且具有澎湃社论风格的文章；"
    "只输出标题和正文。"
)


def load_benchmark_ids() -> set[str]:
    ids = set()
    with BENCHMARK.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                ids.add(r["metadata"]["contId"])
    return ids


def build_input(draft: dict) -> str:
    return "【无风格结构化写作草稿】\n" + json.dumps(draft, ensure_ascii=False, indent=2)


def main() -> None:
    exclude_ids = load_benchmark_ids()
    print(f"benchmark contIds to exclude: {len(exclude_ids)}")

    samples = []
    skipped_no_draft = 0
    skipped_benchmark = 0

    with DRAFT_DATA.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            cont_id = r.get("contId", "")

            if cont_id in exclude_ids:
                skipped_benchmark += 1
                continue

            draft = r.get("draft")
            if not draft or not isinstance(draft, dict):
                skipped_no_draft += 1
                continue

            title = r.get("title", "").strip()
            content = r.get("content", "").strip()
            if not content:
                skipped_no_draft += 1
                continue

            output = f"{title}\n{content}" if title else content

            samples.append({
                "instruction": INSTRUCTION,
                "input": build_input(draft),
                "output": output,
            })

    print(f"skipped (benchmark): {skipped_benchmark}")
    print(f"skipped (no draft/content): {skipped_no_draft}")
    print(f"final samples: {len(samples)}")

    with OUTPUT.open("w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)
    print(f"saved -> {OUTPUT}")


if __name__ == "__main__":
    main()
