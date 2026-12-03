#!/usr/bin/env python3
"""Build a reproducible 100-item benchmark from pengpai_shelun_with_draft.jsonl.

The selector deliberately uses only transparent corpus-derived rules.  It first
rejects malformed/non-editorial pairs, then scores both the reference editorial
and its reverse-generated neutral draft.  A deterministic greedy pass preserves
the corpus's year distribution while discouraging topic duplication.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "pengpai_shelun" / "pengpai_shelun_with_draft.jsonl"
DEFAULT_OUTPUT = ROOT / "benchmark" / "pengpai_shelun_benchmark_100.jsonl"
DEFAULT_MANIFEST = ROOT / "benchmark" / "selection_manifest.jsonl"
DEFAULT_STATS = ROOT / "benchmark" / "benchmark_stats.json"

INSTRUCTION = (
    "你是澎湃新闻社论编辑。请严格依据下面的无风格结构化写作草稿，在不遗漏、"
    "不虚构关键事实的前提下，写成一篇结构完整、论证清晰、语气克制且具有澎湃"
    "社论风格的文章；只输出标题和正文。"
)

ALLOWED_FUNCTIONS = {
    "事件引入", "背景铺垫", "问题分析", "原因归因", "案例举证",
    "对比分析", "政策解读", "建议倡议", "展望结语",
}

HARD_CLICHES = (
    "实践充分证明", "历史和实践表明", "认真贯彻落实", "坚决维护",
    "奋力谱写", "凝聚共识，汇聚力量", "在党的坚强领导下",
    "让我们共同努力", "不断开创新局面",
)
SOFT_CLICHES = (
    "大力推进", "深入推进", "充分体现", "进一步加强", "高度重视",
    "切实保障", "扎实推进", "深刻领会",
)
EXTREME_WORDS = (
    "令人发指", "极其恶劣", "绝对不容", "彻底粉碎", "必将取得",
)
ARTIFACTS = ("责任编辑", "校对：", "本文系", "原标题：", "来源：", "海报设计")

REASON_CAUSAL = ("原因", "在于", "源于", "背后", "之所以", "意味着", "说明", "由此")
REASON_CONTRAST = ("但是", "但也", "然而", "与此同时", "另一方面", "当然", "相较之下")
REASON_PROGRESS = ("不只是", "不仅", "更是", "更重要", "进一步", "从这个角度")
SUGGESTION = ("应当", "应该", "需要", "有必要", "不妨", "亟需", "必须", "要让", "期待")
ENDING = ("才能", "方能", "期待", "值得", "让更多", "如此", "总之", "未来")
SOURCE_MARKERS = ("据", "显示", "发布", "通报", "报告", "数据显示", "统计")

THEMES = (
    ("法治与治理", "法院 检察 司法 法治 法律 条例 监管 执法 治理 处罚 犯罪 权利 责任"),
    ("经济与产业", "经济 消费 投资 股市 金融 企业 市场 产业 房地产 楼市 税 价格 营商"),
    ("就业与社会保障", "就业 招聘 工资 劳动者 职场 养老 老年 适老 社保 救助 困难群众 灵活就业"),
    ("教育与未成年人", "教育 学校 校园 学生 教师 高校 中小学 未成年人 儿童 家长 高考"),
    ("医疗健康", "医疗 医院 医生 药品 医保 健康 疫情 生育 养老院 疾病"),
    ("科技与平台", "科技 人工智能 AI 算法 互联网 平台 数据 隐私 手机 直播 电商 自动驾驶"),
    ("文化与体育", "文化 电影 旅游 文旅 体育 足球 奥运 博物馆 演出 阅读 游戏 非遗"),
    ("生态与公共安全", "生态 环境 污染 气候 防汛 地震 火灾 安全生产 食品安全 灾害 动物"),
    ("城市与公共服务", "城市 交通 地铁 高铁 小区 物业 快递 外卖 公共服务 社区 停车"),
    ("国际与开放", "国际 全球 世界 美国 欧洲 外交 开放 出口 进口 外资 入境 中美"),
)
THEME_TERMS = [(name, terms.split()) for name, terms in THEMES]


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_no}: {exc}") from exc
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def chinese_bigrams(text: str) -> set[str]:
    chars = re.findall(r"[\u4e00-\u9fff]", text)
    return {chars[i] + chars[i + 1] for i in range(len(chars) - 1)}


def title_similarity(a: str, b: str) -> float:
    x, y = chinese_bigrams(a), chinese_bigrams(b)
    return len(x & y) / max(1, len(x | y))


def sentence_lengths(text: str) -> list[int]:
    return [len(s) for s in re.split(r"[。！？!?]+", text) if s.strip()]


def numbers(text: str) -> set[str]:
    return set(re.findall(r"(?<![A-Za-z])\d+(?:\.\d+)?%?", text))


def classify_theme(row: dict) -> str:
    haystack = row["title"] + " " + " ".join(row.get("tags", [])) + " " + row.get("summary", "")
    scores = [(sum(haystack.count(term) for term in terms), name) for name, terms in THEME_TERMS]
    best_score, best_name = max(scores)
    return best_name if best_score else "其他公共议题"


def article_features(row: dict) -> dict:
    text = row["content"]
    opening = text[:180]
    ending = text[-220:]
    lengths = sentence_lengths(text)
    digit_count = len(re.findall(r"\d", text))
    quote_count = len(re.findall(r"[“《]", text))
    return {
        "length": len(text),
        "sentence_count": len(lengths),
        "mean_sentence_length": round(mean(lengths), 2) if lengths else 0,
        "opening_anchor": int(bool(re.search(r"\d|近日|日前|当天|今年|本周|发布|通报|宣布|据", opening))),
        "opening_question": int("？" in opening or "?" in opening),
        "causal_types": sum(any(term in text for term in group) for group in (REASON_CAUSAL, REASON_CONTRAST, REASON_PROGRESS)),
        "causal_hits": sum(text.count(term) for term in REASON_CAUSAL + REASON_CONTRAST + REASON_PROGRESS),
        "suggestion_hits": sum(text.count(term) for term in SUGGESTION),
        "ending_marker": int(any(term in ending for term in ENDING)),
        "source_hits": sum(text.count(term) for term in SOURCE_MARKERS),
        "digit_count": digit_count,
        "quote_count": quote_count,
        "hard_cliche_hits": sum(text.count(term) for term in HARD_CLICHES),
        "soft_cliche_hits": sum(text.count(term) for term in SOFT_CLICHES),
        "extreme_hits": sum(text.count(term) for term in EXTREME_WORDS),
        "exclamation_count": text.count("！") + text.count("!"),
    }


def draft_features(row: dict) -> dict:
    draft = row["draft"]
    sections = draft.get("sections", [])
    drafts = [s.get("draft", "") for s in sections]
    draft_text = "".join(drafts)
    functions = [s.get("function", "") for s in sections]
    extra_numbers = sorted(numbers(draft_text) - numbers(row["content"]))
    content_bi = chinese_bigrams(row["content"])
    section_overlap = []
    for text in drafts:
        grams = chinese_bigrams(text)
        section_overlap.append(len(grams & content_bi) / max(1, len(grams)))
    return {
        "section_count": len(sections),
        "draft_length": len(draft_text),
        "all_functions_valid": int(all(f in ALLOWED_FUNCTIONS for f in functions)),
        "has_opening": int("事件引入" in functions or "背景铺垫" in functions),
        "has_analysis": int(any(f in functions for f in ("问题分析", "原因归因", "对比分析", "政策解读"))),
        "has_close": int(any(f in functions for f in ("建议倡议", "展望结语"))),
        "extra_numbers": extra_numbers,
        "min_section_overlap": round(min(section_overlap), 4) if section_overlap else 0,
        "mean_section_overlap": round(mean(section_overlap), 4) if section_overlap else 0,
        "evaluative_hits": sum(draft_text.count(x) for x in ("显然", "无疑", "令人", "荒谬", "可喜", "必须看到")),
    }


def eligibility(row: dict, af: dict, df: dict) -> tuple[bool, list[str]]:
    reasons = []
    if not row.get("title", "").startswith("【社论】"):
        reasons.append("非标准【社论】标题")
    if not 900 <= af["length"] <= 1400:
        reasons.append("正文长度不在900-1400字")
    if af["sentence_count"] < 14:
        reasons.append("句子数少于14")
    if any(marker in row["content"] for marker in ARTIFACTS):
        reasons.append("含抓取/编辑残留")
    if df["section_count"] not in (6, 7):
        reasons.append("draft不是6-7段")
    if not df["all_functions_valid"]:
        reasons.append("draft含非标准功能标签")
    if not (df["has_opening"] and df["has_analysis"] and df["has_close"]):
        reasons.append("draft缺少引入/分析/收束功能")
    if df["extra_numbers"]:
        reasons.append("draft含正文不可溯源数字")
    if df["min_section_overlap"] < 0.30:
        reasons.append("draft单段与正文词面对应过低")
    return not reasons, reasons


def quality_score(af: dict, df: dict) -> tuple[float, dict]:
    # Reference editorial: 65 points.
    length_score = max(0.0, 6.0 - abs(af["length"] - 1100) / 100.0)
    sentence_score = max(0.0, 4.0 - abs(af["mean_sentence_length"] - 48) / 12.0)
    opening_score = 5.0 * af["opening_anchor"] + min(2.0, 2.0 * af["opening_question"])
    reasoning_score = min(12.0, 3.0 * af["causal_types"] + 0.45 * af["causal_hits"])
    evidence_score = min(10.0, 0.16 * af["digit_count"] + 0.7 * af["source_hits"] + 0.25 * af["quote_count"])
    close_score = 4.0 * af["ending_marker"] + min(4.0, 1.3 * af["suggestion_hits"])
    register_score = max(0.0, 10.0 - 4.0 * af["hard_cliche_hits"] - 0.8 * af["soft_cliche_hits"] - 2.0 * af["extreme_hits"] - 0.8 * af["exclamation_count"])

    # Input/reference pair quality: 35 points.
    draft_structure = 10.0 if df["section_count"] == 7 else 8.5
    draft_roles = 3.0 * (df["has_opening"] + df["has_analysis"] + df["has_close"])
    draft_grounding = 10.0 * min(1.0, df["mean_section_overlap"] / 0.72)
    draft_neutrality = max(0.0, 6.0 - 2.0 * df["evaluative_hits"])

    parts = {
        "article_length": round(length_score, 3),
        "sentence_rhythm": round(sentence_score, 3),
        "event_opening": round(opening_score, 3),
        "reasoning_progression": round(reasoning_score, 3),
        "evidence_specificity": round(evidence_score, 3),
        "suggestion_and_close": round(close_score, 3),
        "restrained_register": round(register_score, 3),
        "draft_structure": round(draft_structure, 3),
        "draft_function_coverage": round(draft_roles, 3),
        "draft_grounding": round(draft_grounding, 3),
        "draft_neutrality": round(draft_neutrality, 3),
    }
    raw = sum(parts.values())
    # The component maxima sum to 92; normalize to an interpretable 0-100.
    score = round(raw / 92.0 * 100.0, 3)
    return score, parts


def largest_remainder_quotas(counts: Counter, total: int) -> dict[str, int]:
    denom = sum(counts.values())
    exact = {k: total * v / denom for k, v in counts.items()}
    quotas = {k: math.floor(v) for k, v in exact.items()}
    left = total - sum(quotas.values())
    order = sorted(counts, key=lambda k: (exact[k] - quotas[k], counts[k], k), reverse=True)
    for key in order[:left]:
        quotas[key] += 1
    return quotas


def select(records: list[dict], size: int) -> tuple[list[dict], dict]:
    eligible = [r for r in records if r["eligible"]]
    if len(eligible) < size:
        raise ValueError(f"only {len(eligible)} eligible records for requested size {size}")

    year_counts = Counter(r["year"] for r in eligible)
    year_quota = largest_remainder_quotas(year_counts, size)
    theme_counts = Counter(r["theme"] for r in eligible)
    theme_target = largest_remainder_quotas(theme_counts, size)
    picked: list[dict] = []
    picked_year = Counter()
    picked_theme = Counter()

    while len(picked) < size:
        candidates = [
            r for r in eligible if not r["selected"] and picked_year[r["year"]] < year_quota[r["year"]]
        ]
        if not candidates:
            raise RuntimeError("selection constraints became infeasible")

        def adjusted(r: dict) -> tuple[float, float, str]:
            deficit = theme_target[r["theme"]] - picked_theme[r["theme"]]
            theme_bonus = 2.0 if deficit > 0 else -1.5 * abs(deficit)
            max_sim = max((title_similarity(r["title"], p["title"]) for p in picked), default=0.0)
            duplicate_penalty = 18.0 * max_sim
            return (r["quality_score"] + theme_bonus - duplicate_penalty, r["quality_score"], r["contId"])

        best = max(candidates, key=adjusted)
        best["selected"] = True
        picked.append(best)
        picked_year[best["year"]] += 1
        picked_theme[best["theme"]] += 1

    return picked, {
        "year_quota": dict(sorted(year_quota.items())),
        "theme_target": dict(sorted(theme_target.items())),
        "selected_years": dict(sorted(picked_year.items())),
        "selected_themes": dict(sorted(picked_theme.items())),
    }


def summarize(rows: list[dict], all_records: list[dict], constraints: dict, input_path: Path) -> dict:
    scores = sorted(r["quality_score"] for r in rows)
    lengths = sorted(r["article_features"]["length"] for r in rows)
    eligible_count = sum(r["eligible"] for r in all_records)
    return {
        "source_file": str(input_path),
        "source_count": len(all_records),
        "eligible_count": eligible_count,
        "benchmark_count": len(rows),
        "selection_method": "hard quality gates + transparent 0-100 pair score + year quotas + topic-diversity greedy selection",
        "quality_score": {"min": scores[0], "mean": round(mean(scores), 3), "median": median(scores), "max": scores[-1]},
        "content_length": {"min": lengths[0], "mean": round(mean(lengths), 2), "median": median(lengths), "max": lengths[-1]},
        **constraints,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--stats", type=Path, default=DEFAULT_STATS)
    parser.add_argument("--size", type=int, default=100)
    args = parser.parse_args()

    source_rows = load_jsonl(args.input)
    ids = [str(r["contId"]) for r in source_rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate contId in source")

    records = []
    row_by_id = {}
    for row in source_rows:
        af = article_features(row)
        df = draft_features(row)
        ok, rejection_reasons = eligibility(row, af, df)
        score, components = quality_score(af, df)
        rec = {
            "contId": str(row["contId"]),
            "title": row["title"],
            "pubTime": row["pubTime"],
            "year": row["pubTime"][:4],
            "theme": classify_theme(row),
            "eligible": ok,
            "rejection_reasons": rejection_reasons,
            "quality_score": score,
            "score_components": components,
            "article_features": af,
            "draft_features": df,
            "selected": False,
        }
        records.append(rec)
        row_by_id[rec["contId"]] = row

    picked, constraints = select(records, args.size)
    picked.sort(key=lambda r: (r["pubTime"], r["contId"]))

    benchmark = []
    for index, rec in enumerate(picked, 1):
        src = row_by_id[rec["contId"]]
        benchmark.append({
            "benchmark_id": f"pp_editorial_{index:03d}",
            "instruction": INSTRUCTION,
            "input": src["draft"],
            "reference_output": {"title": src["title"], "article": src["content"]},
            "metadata": {
                "contId": str(src["contId"]),
                "url": src["url"],
                "pubTime": src["pubTime"],
                "theme": rec["theme"],
                "tags": src.get("tags", []),
                "content_length": src["content_length"],
            },
        })

    selected_ids = {r["contId"] for r in picked}
    for rec in records:
        rec["selected"] = rec["contId"] in selected_ids
    manifest = sorted(records, key=lambda r: (not r["selected"], -r["quality_score"], r["contId"]))

    stats = summarize(picked, records, constraints, args.input.resolve())
    args.stats.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, benchmark)
    write_jsonl(args.manifest, manifest)
    with args.stats.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
