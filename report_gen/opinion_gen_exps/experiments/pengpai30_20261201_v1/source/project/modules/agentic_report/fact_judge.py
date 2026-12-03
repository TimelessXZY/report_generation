"""
双裁判零和评分（Debate-to-Detect + Voting or Consensus）。

流程：
    claim + challenges + evidence
        ↓
    裁判A（支持方视角）独立零和打分 —— 证据维 + 推理维
    裁判B（质疑方视角）独立零和打分 —— 证据维 + 推理维
        ↓
    Sa = (A.evidence_support + A.reasoning_support) / 2
    Sb = (B.evidence_support + B.reasoning_support) / 2
    S  = (Sa + Sb) / 20          # 归一化到 0–1（voting 聚合，裁判互不可见）
        ↓
    S≥0.55 通过 | 0.40–0.55 条件通过 | <0.40 淘汰
"""

from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

from .models import Claim, FactVerdict

# 零和预算：支持分 + 质疑分 = BUDGET
_BUDGET = 10.0

# 决策带（与 payoff 筛选对齐）
PASS_THRESHOLD = 0.55
CONDITIONAL_THRESHOLD = 0.40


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


def _clamp_budget(support: float, challenge: Optional[float] = None) -> Tuple[float, float]:
    """强制零和：support + challenge = BUDGET。"""
    try:
        s = float(support)
    except (TypeError, ValueError):
        s = _BUDGET / 2.0
    s = max(0.0, min(_BUDGET, s))
    if challenge is None:
        c = _BUDGET - s
    else:
        try:
            c = float(challenge)
        except (TypeError, ValueError):
            c = _BUDGET - s
        # 若模型未严格零和，以 support 为准重算 challenge
        if abs(s + c - _BUDGET) > 0.05:
            c = _BUDGET - s
        c = max(0.0, min(_BUDGET, c))
        s = _BUDGET - c
    return round(s, 2), round(c, 2)


class FactJudge:
    """
    双裁判零和事实核验。

    - 裁判互不可见，独立打分（voting 聚合，不做共识协商）
    - 每维必须零和分配预算
    - 单轮判定，不增加裁判间辩论轮数
    """

    def __init__(self, llm: Any, budget: float = _BUDGET, progress=None) -> None:
        self.llm = llm
        self.budget = budget
        self.progress = progress or (lambda message: None)

    def judge_claims(
        self,
        query: str,
        claims: List[Claim],
        debate_challenges: Optional[List[str]] = None,
    ) -> List[FactVerdict]:
        verdicts: List[FactVerdict] = []
        # Claims are independent; both perspectives still score each claim separately.
        # executor.map preserves claim order despite concurrent network requests.
        workers = max(1, min(8, int(os.environ.get("RG_FACT_JUDGE_WORKERS", "3"))))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            results = executor.map(lambda claim: self._judge_one_claim(query, claim, debate_challenges or []), claims)
            for index, verdict in enumerate(results, 1):
                verdicts.append(verdict)
                self.progress(f"事实核验 {index}/{len(claims)}：{verdict.claim_id} → {verdict.band or '已核查'}")
        return verdicts

    def _judge_one_claim(
        self,
        query: str,
        claim: Claim,
        challenges: List[str],
    ) -> FactVerdict:
        evidence_text = "\n".join(
            f"- [{e.paragraph_id}] {e.text}" for e in claim.evidence_refs[:5]
        ) or "（该观点未提供证据引用）"
        relevant = self._find_relevant_challenges(claim, challenges)
        challenges_text = (
            "\n".join(f"- {ch}" for ch in relevant)
            if relevant
            else "（无针对性质询；请自行从证据检验主张）"
        )

        # 两裁判独立调用，互不传入对方结果
        score_a, issues_a, revised_a, raw_a = self._score_as_judge(
            query=query,
            claim=claim,
            evidence_text=evidence_text,
            challenges_text=challenges_text,
            perspective="supportive",
        )
        score_b, issues_b, revised_b, raw_b = self._score_as_judge(
            query=query,
            claim=claim,
            evidence_text=evidence_text,
            challenges_text=challenges_text,
            perspective="skeptical",
        )

        # Sa/Sb 已是 0–budget 的支持强度；S = (Sa+Sb)/(2*budget)
        sa = score_a
        sb = score_b
        s_norm = round((sa + sb) / (2.0 * self.budget), 4)

        if s_norm >= PASS_THRESHOLD:
            band = "pass"
            supported = True
        elif s_norm >= CONDITIONAL_THRESHOLD:
            band = "conditional"
            supported = False
        else:
            band = "reject"
            supported = False

        # 条件/淘汰优先采用质疑方修订；通过时可保留更稳妥修订
        revised = revised_b or revised_a
        if band == "pass" and revised_a and not revised_b:
            revised = revised_a

        issues: List[str] = []
        issues.append(
            f"[零和汇总] Sa={sa:.1f}/10, Sb={sb:.1f}/10, S={s_norm:.3f}, band={band}"
        )
        for tag, iss in (("A支持视角", issues_a), ("B质疑视角", issues_b)):
            for x in iss[:3]:
                issues.append(f"[{tag}] {x}")

        print(
            f"    [双裁判] {claim.id}: Sa={sa:.1f} Sb={sb:.1f} S={s_norm:.3f} → {band}"
        )

        return FactVerdict(
            claim_id=claim.id,
            supported=supported,
            score=s_norm,
            issues=issues,
            revised_text=revised,
            band=band,
            judge_a_support=sa,
            judge_b_support=sb,
            judge_details={
                "budget": self.budget,
                "judge_a": raw_a,
                "judge_b": raw_b,
                "aggregation": "independent_mean_voting",
            },
        )

    def _score_as_judge(
        self,
        query: str,
        claim: Claim,
        evidence_text: str,
        challenges_text: str,
        perspective: str,
    ) -> Tuple[float, List[str], Optional[str], Dict[str, Any]]:
        """
        单裁判零和打分。

        返回
        ----
        support_strength : 0–budget（证据维与推理维支持分的均值）
        issues, revised_text, raw_detail
        """
        if perspective == "supportive":
            role_name = "支持方视角裁判"
            stance_hint = (
                "你倾向于在证据允许的范围内为观点辩护，但仍必须严格零和分配分数；"
                "不能因为同情观点而违反证据。"
            )
        else:
            role_name = "质疑方视角裁判"
            stance_hint = (
                "你专门寻找证据不足、逻辑跳跃与过度推断；"
                "但仍必须严格零和分配分数，有证据支撑的部分应给予相应支持分。"
            )

        prompt = f"""你是{role_name}。请对「主张 vs 质询」做对比式零和评分（不是给绝对分）。

{stance_hint}

主题：{query}

观点ID：{claim.id}
角色：{claim.role}
观点标题：{claim.title}
观点解释：{claim.explanation}

引用证据：
{evidence_text}

反方质询（对照主张使用）：
{challenges_text}

【零和规则】对以下两个维度分别打分，每个维度必须满足：
  evidence_support + evidence_challenge = {int(self.budget)}
  reasoning_support + reasoning_challenge = {int(self.budget)}
分数为 0–{int(self.budget)} 的整数或一位小数。不允许打成五五开敷衍（尽量避免两边都是 {self.budget/2:.0f}，除非证据与质询势均力敌）。

只返回 JSON：
{{
  "evidence_support": 0到{int(self.budget)},
  "evidence_challenge": 0到{int(self.budget)},
  "reasoning_support": 0到{int(self.budget)},
  "reasoning_challenge": 0到{int(self.budget)},
  "issues": ["具体问题，若无则为空列表"],
  "revised_text": "若主张过度推断，给出更稳妥修订；否则空字符串"
}}
"""

        system_message = (
            f"你是{role_name}。严格遵守零和约束，独立评判，不要猜测其他裁判的分数。"
        )
        raw = self.llm.chat(prompt, temperature=0.1, system_message=system_message)
        data = _extract_json(raw or "")
        if not isinstance(data, dict):
            data = {}

        e_s, e_c = _clamp_budget(
            data.get("evidence_support", self.budget / 2),
            data.get("evidence_challenge"),
        )
        r_s, r_c = _clamp_budget(
            data.get("reasoning_support", self.budget / 2),
            data.get("reasoning_challenge"),
        )
        support_strength = round((e_s + r_s) / 2.0, 2)
        issues = [str(x).strip() for x in data.get("issues", []) if str(x).strip()]
        revised = (data.get("revised_text") or "").strip() or None
        detail = {
            "perspective": perspective,
            "evidence_support": e_s,
            "evidence_challenge": e_c,
            "reasoning_support": r_s,
            "reasoning_challenge": r_c,
            "support_strength": support_strength,
        }
        return support_strength, issues, revised, detail

    @staticmethod
    def _find_relevant_challenges(claim: Claim, challenges: List[str]) -> List[str]:
        relevant = []
        for ch in challenges:
            if claim.id in ch or claim.title in ch:
                relevant.append(ch)
        if not relevant and challenges:
            relevant = challenges[:3]
        return relevant
