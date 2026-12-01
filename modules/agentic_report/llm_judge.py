#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
终稿四维 LLM 评测（无人审阅时的主质量信号）。

维度：
  1. evidence_feel   证据感
  2. argumentation   论证力
  3. viewpoint_breadth 视角宽度
  4. robustness      稳健性

设计：
  - temperature=0，强制 JSON + 原文引用
  - 先做数字/专名 grounding 清单，再打四维分
  - 可选对照 metrics.json 做一致性降权（自动红灯时压分）
"""

from __future__ import annotations

from modules.runtime_secrets import get_api_key

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from modules.agentic_report.metrics import (
    _as_claim_dicts,
    _evidence_corpus,
    _extract_tokens,
    _strip_report_meta,
)
from modules.agentic_report.models import Claim, GameResult

DIMENSIONS = (
    "evidence_feel",
    "argumentation",
    "viewpoint_breadth",
    "robustness",
)

DIM_LABELS = {
    "evidence_feel": "证据感",
    "argumentation": "论证力",
    "viewpoint_breadth": "视角宽度",
    "robustness": "稳健性",
}

SYSTEM_MSG = (
    "你是严肃的中文社论质量评审员。只根据给定终稿与证据语料评判，"
    "不得编造报告中不存在的句子。评分要苛刻、可复核，输出严格 JSON。"
    "各维 score 必须是 1–5 整数；同时给出 confidence 与 deductions，"
    "小数调整分由下游规则计算，你不要自行输出小数分。"
)

# 扣分码 → 默认落在哪一维（模型未标 dimension 时）
_DEDUCTION_DIM_HINT = {
    "unsupported_fact": "evidence_feel",
    "weak_citation": "evidence_feel",
    "slogan_only": "argumentation",
    "weak_mechanism": "argumentation",
    "single_voice": "viewpoint_breadth",
    "no_tradeoff": "argumentation",
    "overclaim": "robustness",
    "absolute_language": "robustness",
}

_SEVERITY_DELTA = {
    "major": 0.5,
    "moderate": 0.35,
    "minor": 0.25,
}

_CONFIDENCE_DELTA = {
    "high": 0.0,
    "medium": 0.25,
    "low": 0.5,
}


def _extract_json(raw: str) -> Any:
    if not raw:
        return {}
    text = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {}


def _clamp_score(v: Any, default: float = 3.0) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        x = default
    return round(max(1.0, min(5.0, x)), 2)


def _clamp_int_score(v: Any, default: int = 3) -> int:
    """模型原始分强制为 1–5 整数（四舍五入后再夹紧）。"""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    return int(max(1, min(5, round(x))))


def _normalize_confidence(v: Any) -> str:
    if v is None:
        return "medium"
    if isinstance(v, (int, float)):
        x = float(v)
        if x >= 0.75:
            return "high"
        if x >= 0.45:
            return "medium"
        return "low"
    s = str(v).strip().lower()
    if s in {"high", "高", "h"}:
        return "high"
    if s in {"low", "低", "l"}:
        return "low"
    if s in {"medium", "med", "中", "m"}:
        return "medium"
    return "medium"


def _normalize_deductions(raw: Any, default_dim: Optional[str] = None) -> List[Dict[str, str]]:
    if not raw:
        return []
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    out: List[Dict[str, str]] = []
    for item in raw[:12]:
        if isinstance(item, str):
            out.append(
                {
                    "code": "other",
                    "severity": "minor",
                    "detail": item.strip(),
                    "dimension": default_dim or "",
                }
            )
            continue
        if not isinstance(item, dict):
            continue
        code = str(item.get("code") or "other").strip() or "other"
        sev = str(item.get("severity") or "minor").strip().lower()
        if sev not in _SEVERITY_DELTA:
            sev = "minor"
        dim = str(item.get("dimension") or default_dim or _DEDUCTION_DIM_HINT.get(code, "")).strip()
        out.append(
            {
                "code": code,
                "severity": sev,
                "detail": str(item.get("detail") or "").strip(),
                "dimension": dim,
            }
        )
    return out


def _round_quarter(x: float) -> float:
    return round(max(1.0, min(5.0, round(x * 4) / 4.0)), 2)


def _truncate(text: str, max_chars: int) -> str:
    text = text or ""
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 20] + "\n…[截断]…"


def _build_candidate_facts(report_text: str, limit: int = 24) -> List[str]:
    tokens = _extract_tokens(_strip_report_meta(report_text))
    return tokens[:limit]


def _build_prompt(
    query: str,
    report_text: str,
    evidence_text: str,
    candidate_facts: Sequence[str],
    auto_metrics_hint: Optional[Dict[str, Any]] = None,
) -> str:
    facts_block = "\n".join(f"- {t}" for t in candidate_facts) or "- （未抽到关键数字/专名）"
    hint = ""
    if auto_metrics_hint:
        hint = (
            "\n【自动指标提示，仅供交叉验证，不可替代原文阅读】\n"
            + json.dumps(auto_metrics_hint, ensure_ascii=False, indent=2)
            + "\n"
        )

    return f"""请评审下列社论终稿质量。

【查询主题】
{query}

【待评终稿】
{_truncate(report_text, 7000)}

【可用证据语料（来自本次检索/观点引用，可能不完整）】
{_truncate(evidence_text, 5000)}

【候选关键数字/计划名（请逐项判定 supported / unsupported / unsure）】
{facts_block}
{hint}
请只输出一个 JSON 对象，格式如下：
{{
  "grounding": [
    {{"item": "原文中的数字或专名", "status": "supported|unsupported|unsure", "note": "一句说明"}}
  ],
  "dimensions": {{
    "evidence_feel": {{
      "score": 1到5的整数,
      "confidence": "high|medium|low",
      "deductions": [
        {{"code": "unsupported_fact|weak_citation|other", "severity": "minor|moderate|major", "detail": "一句"}}
      ],
      "rationale": "2-4句",
      "quotes": ["必须摘自终稿的短句"]
    }},
    "argumentation": {{
      "score": 1到5的整数,
      "confidence": "high|medium|low",
      "deductions": [
        {{"code": "slogan_only|weak_mechanism|no_tradeoff|other", "severity": "minor|moderate|major", "detail": "一句"}}
      ],
      "rationale": "是否有因果/取舍，还是口号堆砌",
      "quotes": ["短句"]
    }},
    "viewpoint_breadth": {{
      "score": 1到5的整数,
      "confidence": "high|medium|low",
      "deductions": [
        {{"code": "single_voice|other", "severity": "minor|moderate|major", "detail": "一句"}}
      ],
      "rationale": "是否只有一种声音",
      "quotes": ["短句"]
    }},
    "robustness": {{
      "score": 1到5的整数,
      "confidence": "high|medium|low",
      "deductions": [
        {{"code": "overclaim|absolute_language|other", "severity": "minor|moderate|major", "detail": "一句"}}
      ],
      "rationale": "不确定处是否留余地，有无过度断言",
      "quotes": ["短句"]
    }}
  }},
  "global_deductions": [
    {{"code": "...", "severity": "minor|moderate|major", "dimension": "evidence_feel|argumentation|viewpoint_breadth|robustness", "detail": "一句"}}
  ],
  "overall_comment": "一句话总评",
  "red_flags": ["可选，列出明显问题"]
}}

硬性要求：
1) 各维 score 只能是整数 1/2/3/4/5，禁止小数。
2) 默认中心是 3（中等可用）；给 4 必须有明确优点；给 5 必须几乎无硬伤。
3) 有问题就写入 deductions，不要“心里扣分但表面仍打满 4”。
4) confidence：证据不足/边界模糊用 low；较有把握用 high。
5) 不要输出 adjusted_score；小数调整分由规则计算。

评分锚点：
1=明显不合格；2=较差；3=中等可用；4=良好；5=优秀且少硬伤。
证据感：关键数字/计划若在证据语料中找不到 → 必须有 deductions，且 score 通常 ≤3。
论证力：只有排比口号、缺少机制/取舍 → ≤2，并标 slogan_only 或 weak_mechanism。
视角宽度：全文单一颂扬或单一批判 → ≤2，并标 single_voice。
稳健性：大量绝对判断 → ≤2，并标 overclaim/absolute_language。
"""


def _normalize_payload(data: Dict[str, Any], candidate_facts: Sequence[str]) -> Dict[str, Any]:
    dims_in = data.get("dimensions") or {}
    dims_out: Dict[str, Any] = {}
    scores: List[int] = []
    for key in DIMENSIONS:
        block = dims_in.get(key) or {}
        score = _clamp_int_score(block.get("score"), 3)
        quotes = block.get("quotes") or []
        if isinstance(quotes, str):
            quotes = [quotes]
        quotes = [str(q).strip() for q in quotes if str(q).strip()][:4]
        deductions = _normalize_deductions(block.get("deductions"), default_dim=key)
        dims_out[key] = {
            "score": score,
            "confidence": _normalize_confidence(block.get("confidence")),
            "deductions": deductions,
            "rationale": str(block.get("rationale") or "").strip(),
            "quotes": quotes,
        }
        scores.append(score)

    grounding = data.get("grounding") or []
    if not isinstance(grounding, list):
        grounding = []
    norm_g = []
    for g in grounding[:40]:
        if not isinstance(g, dict):
            continue
        status = str(g.get("status") or "unsure").lower().strip()
        if status not in {"supported", "unsupported", "unsure"}:
            status = "unsure"
        norm_g.append(
            {
                "item": str(g.get("item") or "").strip(),
                "status": status,
                "note": str(g.get("note") or "").strip(),
            }
        )
    seen = {g["item"] for g in norm_g if g["item"]}
    for t in candidate_facts:
        if t not in seen:
            norm_g.append({"item": t, "status": "unsure", "note": "模型未单独判定"})

    supported = sum(1 for g in norm_g if g["status"] == "supported")
    unsupported = sum(1 for g in norm_g if g["status"] == "unsupported")
    unsure = sum(1 for g in norm_g if g["status"] == "unsure")
    judged = supported + unsupported + unsure
    grounding_rate = (supported / judged) if judged else None

    red_flags = data.get("red_flags") or []
    if isinstance(red_flags, str):
        red_flags = [red_flags]
    red_flags = [str(x).strip() for x in red_flags if str(x).strip()]

    global_deductions = _normalize_deductions(data.get("global_deductions"))

    return {
        "grounding": norm_g,
        "grounding_summary": {
            "supported": supported,
            "unsupported": unsupported,
            "unsure": unsure,
            "supported_rate": grounding_rate,
        },
        "dimensions": dims_out,
        "global_deductions": global_deductions,
        "mean_score": round(sum(scores) / len(scores), 3) if scores else None,
        "overall_comment": str(data.get("overall_comment") or "").strip(),
        "red_flags": red_flags,
    }


def synthesize_adjusted_scores(
    judge: Dict[str, Any],
    metrics: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    整数原始分 + confidence/扣分项 + metrics/grounding 规则 → 调整分（0.25 步进）。

    adjusted = score
               - confidence_delta
               - sum(severity_delta for deductions)
               - rule_penalties
    """
    dims = judge.get("dimensions") or {}
    adjusted = {k: dict(v) for k, v in dims.items()}
    for block in adjusted.values():
        block["adjustment_steps"] = []
        block["adjusted_score"] = float(block.get("score") or 3)

    penalties: List[str] = []

    def _penalize(dim_key: str, delta: float, reason: str) -> None:
        if delta <= 0 or dim_key not in adjusted:
            return
        block = adjusted[dim_key]
        before = float(block["adjusted_score"])
        after = before - delta
        block["adjusted_score"] = after
        block["adjustment_steps"].append(
            {"delta": -round(delta, 2), "reason": reason, "before": before, "after": after}
        )
        penalties.append(f"{DIM_LABELS.get(dim_key, dim_key)}: {reason} (−{delta:.2f})")

    # 1) confidence
    for key, block in adjusted.items():
        conf = _normalize_confidence(block.get("confidence"))
        block["confidence"] = conf
        delta = _CONFIDENCE_DELTA.get(conf, 0.25)
        if delta:
            _penalize(key, delta, f"confidence={conf}")

    # 2) per-dimension deductions
    for key, block in adjusted.items():
        for d in block.get("deductions") or []:
            sev = d.get("severity") or "minor"
            delta = _SEVERITY_DELTA.get(sev, 0.25)
            code = d.get("code") or "other"
            detail = d.get("detail") or ""
            reason = f"deduction[{code}/{sev}]" + (f" {detail}" if detail else "")
            _penalize(key, delta, reason)

    # 3) global deductions
    for d in judge.get("global_deductions") or []:
        dim = d.get("dimension") or _DEDUCTION_DIM_HINT.get(d.get("code") or "", "")
        if dim not in adjusted:
            # 均摊到四维各 1/4，避免丢扣分
            sev = d.get("severity") or "minor"
            delta = _SEVERITY_DELTA.get(sev, 0.25) / 4.0
            for key in DIMENSIONS:
                _penalize(key, delta, f"global_deduction[{d.get('code')}/{sev}] 均摊")
            continue
        sev = d.get("severity") or "minor"
        delta = _SEVERITY_DELTA.get(sev, 0.25)
        _penalize(dim, delta, f"global_deduction[{d.get('code')}/{sev}] {d.get('detail') or ''}".strip())

    # 4) grounding 规则
    gsum = judge.get("grounding_summary") or {}
    unsup = int(gsum.get("unsupported") or 0)
    unsure = int(gsum.get("unsure") or 0)
    rate = gsum.get("supported_rate")
    if unsup >= 1:
        _penalize("evidence_feel", min(1.0, 0.35 * unsup), f"grounding unsupported={unsup}")
    if unsure >= 3:
        _penalize("evidence_feel", 0.25, f"grounding unsure={unsure}")
    if rate is not None and rate < 0.7:
        _penalize("evidence_feel", 0.35, f"grounding supported_rate={rate:.3f}<0.7")

    # 5) metrics 规则
    process = (metrics or {}).get("process") or {}
    report_m = (metrics or {}).get("report") or {}
    n_claims = int(process.get("n_claims") or 0)
    cross = (process.get("claim_similarity") or {}).get("cross_role_mean")
    trace = (report_m.get("evidence_traceability") or {}).get("rate")
    if trace is None:
        trace = (process.get("claim_evidence_traceability") or {}).get("rate")
    hedge = report_m.get("hedging") or {}
    abs_hits = int(hedge.get("absolute_hits") or 0)
    cautious_ratio = hedge.get("cautious_ratio")
    n_roles = int(process.get("n_roles") or 0)

    if n_claims <= 0:
        _penalize("viewpoint_breadth", 0.5, "旧版/空过程：n_claims=0，视角可信度下降")
        _penalize("evidence_feel", 0.25, "旧版/空过程：缺少 claim 证据链")
    if n_roles == 1:
        _penalize("viewpoint_breadth", 0.35, "角色种类=1")
    if cross is not None and cross >= 0.22:
        _penalize("viewpoint_breadth", 0.35 if cross < 0.3 else 0.5, f"跨角色相似度={cross:.3f}")
    if trace is not None and trace < 0.55:
        _penalize("evidence_feel", 0.35 if trace >= 0.4 else 0.6, f"终稿可追溯率={trace:.3f}")
    if abs_hits >= 2:
        _penalize("robustness", min(0.75, 0.25 * abs_hits), f"绝对用语命中={abs_hits}")
    if cautious_ratio is not None and cautious_ratio < 0.5:
        _penalize("robustness", 0.25, f"谨慎占比={cautious_ratio:.3f}<0.5")

    # 6) 反塌缩：四维原始分全相同且≥4，又几乎无扣分时，整体轻压
    raw_scores = [int(adjusted[k].get("score") or 0) for k in DIMENSIONS if k in adjusted]
    if len(set(raw_scores)) == 1 and raw_scores and raw_scores[0] >= 4:
        total_ded = sum(len(adjusted[k].get("deductions") or []) for k in DIMENSIONS)
        total_ded += len(judge.get("global_deductions") or [])
        if total_ded == 0 and unsup == 0:
            for key in DIMENSIONS:
                _penalize(key, 0.25, "四维同分且无扣分，抑制分数塌缩")

    # 收尾：0.25 步进夹紧
    for key, block in adjusted.items():
        block["adjusted_score"] = _round_quarter(float(block["adjusted_score"]))

    adj_scores = [float(adjusted[k]["adjusted_score"]) for k in DIMENSIONS if k in adjusted]
    judge["dimensions"] = adjusted
    judge["penalties"] = penalties
    judge["adjusted_mean_score"] = (
        round(sum(adj_scores) / len(adj_scores), 3) if adj_scores else None
    )
    judge["scoring_protocol"] = "integer_score + confidence/deductions + rule_adjusted"
    return judge


# 兼容旧名
def apply_metrics_consistency(
    judge: Dict[str, Any],
    metrics: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    return synthesize_adjusted_scores(judge, metrics)


def judge_report_quality(
    llm: Any,
    *,
    query: str,
    report_text: str,
    evidence_text: str = "",
    metrics: Optional[Dict[str, Any]] = None,
    report_path: Optional[str] = None,
) -> Dict[str, Any]:
    """调用 LLM 评测终稿，返回可落盘 dict。"""
    if not (report_text or "").strip():
        raise ValueError("report_text 为空，无法评测")

    candidate_facts = _build_candidate_facts(report_text)
    auto_hint = None
    if metrics:
        p = metrics.get("process") or {}
        r = metrics.get("report") or {}
        auto_hint = {
            "n_claims": p.get("n_claims"),
            "n_roles": p.get("n_roles"),
            "cross_role_similarity": (p.get("claim_similarity") or {}).get("cross_role_mean"),
            "report_traceability": (r.get("evidence_traceability") or {}).get("rate"),
            "claim_traceability": (p.get("claim_evidence_traceability") or {}).get("rate"),
            "cautious_ratio": (r.get("hedging") or {}).get("cautious_ratio"),
            "absolute_hits": (r.get("hedging") or {}).get("absolute_hits"),
            "role_counts": p.get("role_counts"),
        }

    prompt = _build_prompt(
        query=query,
        report_text=report_text,
        evidence_text=evidence_text,
        candidate_facts=candidate_facts,
        auto_metrics_hint=auto_hint,
    )
    raw = llm.chat(prompt, temperature=0.0, system_message=SYSTEM_MSG) or ""
    parsed = _extract_json(raw)
    if not parsed:
        # 一次轻量重试
        raw = llm.chat(
            prompt + "\n\n上次未输出合法 JSON，请只输出 JSON 对象。",
            temperature=0.0,
            system_message=SYSTEM_MSG,
        ) or ""
        parsed = _extract_json(raw)

    normalized = _normalize_payload(parsed if isinstance(parsed, dict) else {}, candidate_facts)
    normalized = synthesize_adjusted_scores(normalized, metrics)
    normalized.update(
        {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "query": query,
            "report_path": report_path,
            "raw_ok": bool(parsed),
            "candidate_facts": candidate_facts,
        }
    )
    return normalized


def judge_to_markdown(result: Dict[str, Any]) -> str:
    gsum = result.get("grounding_summary") or {}
    lines = [
        "# 终稿 LLM 四维评测",
        "",
        f"- **查询**: {result.get('query') or '—'}",
        f"- **生成时间**: {result.get('generated_at') or '—'}",
        f"- **终稿路径**: {result.get('report_path') or '—'}",
        f"- **协议**: {result.get('scoring_protocol') or 'integer_score + confidence/deductions + rule_adjusted'}",
        f"- **原始分均值（整数）**: {result.get('mean_score') if result.get('mean_score') is not None else '—'}",
        f"- **规则调整后均值**: {result.get('adjusted_mean_score') if result.get('adjusted_mean_score') is not None else '—'}",
        "",
        "> 模型只打 1–5 整数，并给出 confidence / deductions；"
        "调整分由规则合成（0.25 步进），会叠加 grounding 与 metrics 扣分。",
        "",
        "## 总评",
        "",
        result.get("overall_comment") or "_（无）_",
        "",
    ]

    flags = result.get("red_flags") or []
    if flags:
        lines.append("## 红旗")
        lines.append("")
        for f in flags:
            lines.append(f"- {f}")
        lines.append("")

    pens = result.get("penalties") or []
    if pens:
        lines.append("## 规则调整明细")
        lines.append("")
        for p in pens:
            lines.append(f"- {p}")
        lines.append("")

    lines.extend(
        [
            "## 四维评分",
            "",
            "| 维度 | 原始分 | confidence | 调整分 | 理由 |",
            "|------|--------|------------|--------|------|",
        ]
    )
    dims = result.get("dimensions") or {}
    for key in DIMENSIONS:
        block = dims.get(key) or {}
        label = DIM_LABELS.get(key, key)
        lines.append(
            f"| {label} | {block.get('score', '—')} | {block.get('confidence', '—')} | "
            f"{block.get('adjusted_score', block.get('score', '—'))} | "
            f"{(block.get('rationale') or '').replace('|', '/')} |"
        )
    lines.append("")

    for key in DIMENSIONS:
        block = dims.get(key) or {}
        label = DIM_LABELS.get(key, key)
        lines.append(f"### {label}")
        lines.append("")
        deds = block.get("deductions") or []
        if deds:
            lines.append("扣分项：")
            for d in deds:
                lines.append(
                    f"- `{d.get('code')}` / {d.get('severity')}: {d.get('detail') or '—'}"
                )
            lines.append("")
        steps = block.get("adjustment_steps") or []
        if steps:
            lines.append("调整步骤：")
            for s in steps:
                lines.append(
                    f"- {s.get('reason')} → {s.get('before')} {s.get('delta')} = {s.get('after')}"
                )
            lines.append("")
        quotes = block.get("quotes") or []
        if quotes:
            for q in quotes:
                lines.append(f"> {q}")
            lines.append("")
        else:
            lines.append("_无引用_")
            lines.append("")

    gded = result.get("global_deductions") or []
    if gded:
        lines.append("## 全局扣分项")
        lines.append("")
        for d in gded:
            lines.append(
                f"- [{d.get('dimension') or '—'}] `{d.get('code')}` / {d.get('severity')}: "
                f"{d.get('detail') or '—'}"
            )
        lines.append("")

    lines.extend(
        [
            "## Grounding（关键数字/专名）",
            "",
            f"- supported: {gsum.get('supported', 0)}",
            f"- unsupported: {gsum.get('unsupported', 0)}",
            f"- unsure: {gsum.get('unsure', 0)}",
            f"- supported_rate: {gsum.get('supported_rate') if gsum.get('supported_rate') is not None else '—'}",
            "",
            "| 项目 | 状态 | 说明 |",
            "|------|------|------|",
        ]
    )
    for g in result.get("grounding") or []:
        lines.append(
            f"| {g.get('item', '')} | {g.get('status', '')} | "
            f"{(g.get('note') or '').replace('|', '/')} |"
        )
    lines.append("")
    return "\n".join(lines)


def save_llm_judge(
    artifacts_dir: Union[str, Path],
    result: Dict[str, Any],
    *,
    json_name: str = "llm_judge.json",
    md_name: str = "llm_judge.md",
) -> Dict[str, Path]:
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / json_name
    md_path = out_dir / md_name
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(judge_to_markdown(result), encoding="utf-8")
    return {"json": json_path, "md": md_path}


def evidence_text_from_game_result(game_result: Union[GameResult, dict]) -> str:
    if isinstance(game_result, GameResult):
        claims = game_result.claims
    else:
        claims = (game_result or {}).get("claims") or []
    return _evidence_corpus(_as_claim_dicts(claims))


def build_and_save_llm_judge(
    artifacts_dir: Union[str, Path],
    llm: Any,
    *,
    query: str,
    report_text: str,
    game_result: Optional[Union[GameResult, dict]] = None,
    evidence_text: str = "",
    metrics: Optional[Dict[str, Any]] = None,
    report_path: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Path]]:
    if not evidence_text and game_result is not None:
        evidence_text = evidence_text_from_game_result(game_result)
    if metrics is None:
        metrics_path = Path(artifacts_dir) / "metrics.json"
        if metrics_path.exists():
            try:
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            except Exception:
                metrics = None
    result = judge_report_quality(
        llm,
        query=query,
        report_text=report_text,
        evidence_text=evidence_text,
        metrics=metrics,
        report_path=report_path,
    )
    paths = save_llm_judge(artifacts_dir, result)
    return result, paths


def llm_judge_from_artifacts_dir(
    artifacts_dir: Union[str, Path],
    llm: Any,
    *,
    report_path: Optional[Union[str, Path]] = None,
    style: str = "shelun",
) -> Tuple[Dict[str, Any], Dict[str, Path]]:
    """离线对已有 run 补算 LLM 评测。"""
    d = Path(artifacts_dir)
    agentic_path = d / f"agentic_{style}.json"
    if not agentic_path.exists():
        cands = sorted(d.glob("agentic_*.json"))
        if not cands:
            raise FileNotFoundError(f"未找到 agentic_*.json: {d}")
        agentic_path = cands[0]
    payload = json.loads(agentic_path.read_text(encoding="utf-8"))
    query = payload.get("query") or ""

    rp: Optional[Path] = Path(report_path) if report_path else None
    if rp is None:
        meta = d / "metrics.json"
        if meta.exists():
            try:
                m = json.loads(meta.read_text(encoding="utf-8"))
                if m.get("report_path"):
                    rp = Path(m["report_path"])
            except Exception:
                rp = None
    if rp is None or not rp.exists():
        raise FileNotFoundError(f"未找到终稿报告，请用 --report 指定: {d}")

    report_text = rp.read_text(encoding="utf-8")
    return build_and_save_llm_judge(
        d,
        llm,
        query=query,
        report_text=report_text,
        game_result=payload,
        report_path=str(rp),
    )


if __name__ == "__main__":
    import argparse
    import os
    import sys

    # 保证可从项目根运行
    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from models_inference.api_model import APIModel

    # 与 tweet_clustering_report_clean.TweetClustering 默认保持一致
    _DEFAULT_API_KEY = get_api_key("default")
    _DEFAULT_API_URL = "https://api.siliconflow.cn/v1"
    _DEFAULT_MODEL = "Qwen/Qwen2.5-32B-Instruct"

    parser = argparse.ArgumentParser(description="对一次 run 的终稿做 LLM 四维评测")
    parser.add_argument("artifacts_dir", type=str)
    parser.add_argument("--report", type=str, default="")
    parser.add_argument("--style", type=str, default="shelun")
    parser.add_argument(
        "--model",
        type=str,
        default=os.getenv("LLM_MODEL", _DEFAULT_MODEL),
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=os.getenv("LLM_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or _DEFAULT_API_KEY,
    )
    parser.add_argument(
        "--api-url",
        type=str,
        default=os.getenv("LLM_API_URL", _DEFAULT_API_URL),
    )
    args = parser.parse_args()

    llm = APIModel(model=args.model, api_key=args.api_key, api_url=args.api_url)
    result, paths = llm_judge_from_artifacts_dir(
        args.artifacts_dir,
        llm,
        report_path=args.report or None,
        style=args.style,
    )
    print(f"llm_judge.json -> {paths['json']}")
    print(f"llm_judge.md   -> {paths['md']}")
    print(
        json.dumps(
            {
                "mean_score": result.get("mean_score"),
                "adjusted_mean_score": result.get("adjusted_mean_score"),
                "grounding_summary": result.get("grounding_summary"),
                "penalties": result.get("penalties"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
