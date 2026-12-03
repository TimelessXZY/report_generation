"""
收益函数：对每个 Claim 综合打分，筛选进入最终报告的高质量观点。

评分维度及权重：
  事实支撑度   35%  (fact_verdict.score)
  证据覆盖度   20%  (evidence_refs 数量)
  LLM 自评信心  15%  (claim.confidence)
  区域国别相关性 15%  (角色加成)
  社论张力      15%  (stance 多样性加成)

筛选规则（与双裁判零和 band 对齐）：
  1. fact_score >= 0.55 → 正式通过
  2. 0.40 <= fact_score < 0.55 → 条件保底（优先 revised_text）
  3. fact_score < 0.40 → 硬淘汰
  4. 每个通过/条件入选的角色至少保留 1 条（角色保底）
  5. 标题/解释语义高度相似时只保留 payoff 最高者（含跨聚类）
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .models import Claim, FactVerdict

# 与 fact_judge.PASS_THRESHOLD / CONDITIONAL_THRESHOLD 对齐
_PASS_THRESHOLD = 0.55
_CONDITIONAL_THRESHOLD = 0.40
_DEFAULT_RESCUE_FLOOR = 0.40

# 提供区域背景的角色享有加成
_REGIONAL_ROLES = {"regional_expert", "political_expert", "security_expert", "social_culture_expert"}

# 有批判或谨慎立场的观点在社论中能制造张力
_TENSION_STANCES = {"cautious", "critical"}

# 标题/解释相似度超过该阈值视为重复
_DEFAULT_SIM_THRESHOLD = 0.45


def _regional_relevance(claim: Claim) -> float:
    return 1.0 if claim.role in _REGIONAL_ROLES else 0.6


def _editorial_tension(claim: Claim) -> float:
    return 1.0 if claim.stance in _TENSION_STANCES else 0.5


def score_claim(claim: Claim, verdict: Optional[FactVerdict]) -> float:
    """计算单个 Claim 的综合收益分（0-1）。"""
    fact_score = verdict.score if verdict else 0.0
    evidence_coverage = min(len(claim.evidence_refs) / 3.0, 1.0)
    confidence = max(0.0, min(claim.confidence, 1.0))
    regional = _regional_relevance(claim)
    tension = _editorial_tension(claim)

    total = (
        0.35 * fact_score
        + 0.20 * evidence_coverage
        + 0.15 * confidence
        + 0.15 * regional
        + 0.15 * tension
    )
    return round(total, 4)


def _char_bigrams(text: str) -> Set[str]:
    s = re.sub(r"\s+", "", text or "")
    if len(s) < 2:
        return {s} if s else set()
    return {s[i : i + 2] for i in range(len(s) - 1)}


def claim_text_similarity(a: Claim, b: Claim) -> float:
    """标题 + 解释的字符 bigram Jaccard，用于去重。"""
    ta = f"{a.title}{(a.explanation or '')[:80]}"
    tb = f"{b.title}{(b.explanation or '')[:80]}"
    sa, sb = _char_bigrams(ta), _char_bigrams(tb)
    if not sa or not sb:
        return 1.0 if (a.title or "") == (b.title or "") and a.title else 0.0
    return len(sa & sb) / len(sa | sb)


def _is_duplicate(
    claim: Claim,
    selected: Sequence[Claim],
    sim_threshold: float = _DEFAULT_SIM_THRESHOLD,
) -> bool:
    for other in selected:
        # 标题完全相同直接判重
        if (claim.title or "").strip() and claim.title.strip() == (other.title or "").strip():
            return True
        if claim_text_similarity(claim, other) >= sim_threshold:
            return True
    return False


def _apply_revised_text(claim: Claim, verdict: Optional[FactVerdict]) -> Claim:
    """条件入选时优先采用裁判修订表述，降低过度推断风险。"""
    if not verdict or not (verdict.revised_text or "").strip():
        return claim
    return Claim(
        id=claim.id,
        cluster_id=claim.cluster_id,
        role=claim.role,
        title=claim.title,
        explanation=verdict.revised_text.strip(),
        evidence_refs=list(claim.evidence_refs),
        stance=claim.stance,
        confidence=min(claim.confidence, 0.55),
    )


def _pick_from_scored(
    scored: List[Tuple[float, Claim]],
    prior: List[Claim],
    top_n: int,
    ensure_role_diversity: bool,
    sim_threshold: float,
) -> Tuple[List[Claim], Dict[str, float]]:
    selected: List[Claim] = []
    payoff_scores: Dict[str, float] = {}

    if ensure_role_diversity:
        roles_seen: Set[str] = set()
        for s, c in scored:
            if c.role in roles_seen:
                continue
            if _is_duplicate(c, selected + prior, sim_threshold=sim_threshold):
                continue
            selected.append(c)
            payoff_scores[c.id] = s
            roles_seen.add(c.role)
            if len(selected) >= top_n:
                break

    if len(selected) < top_n:
        for s, c in scored:
            if c.id in payoff_scores:
                continue
            if _is_duplicate(c, selected + prior, sim_threshold=sim_threshold):
                continue
            selected.append(c)
            payoff_scores[c.id] = s
            if len(selected) >= top_n:
                break

    selected.sort(key=lambda c: payoff_scores.get(c.id, 0.0), reverse=True)
    return selected, payoff_scores


def select_top_claims(
    claims: List[Claim],
    verdicts: List[FactVerdict],
    min_fact_score: float = _PASS_THRESHOLD,
    top_n: int = 6,
    prior_selected: Optional[List[Claim]] = None,
    ensure_role_diversity: bool = True,
    sim_threshold: float = _DEFAULT_SIM_THRESHOLD,
    rescue_floor: float = _DEFAULT_RESCUE_FLOOR,
    rescue_top_n: int = 2,
) -> Tuple[List[Claim], Dict[str, float]]:
    """
    筛选出进入最终报告的 Top-N 观点。

    与双裁判零和 band 对齐
    ----------------------
    1. fact_score >= 0.55 → 正式入选池
    2. 0.40 <= fact < 0.55 → 仅当正式池不足时条件保底（用 revised_text）
    3. fact < 0.40 → 永不入选
    4. 角色保底 + 跨已选去重
    """
    verdict_by_id: Dict[str, FactVerdict] = {v.claim_id: v for v in verdicts}
    prior = list(prior_selected or [])

    scored: List[Tuple[float, Claim]] = []
    rescue_pool: List[Tuple[float, float, Claim]] = []  # (fact, payoff, claim)
    hard_drop = 0

    for c in claims:
        v = verdict_by_id.get(c.id)
        fact = v.score if v else 0.0
        if fact < rescue_floor:
            hard_drop += 1
            continue
        if _is_duplicate(c, prior, sim_threshold=sim_threshold):
            hard_drop += 1
            continue
        payoff = score_claim(c, v)
        if fact >= min_fact_score:
            scored.append((payoff, c))
        else:
            # 条件池：尚未达正式门槛，但可在空结果时救援
            rescued = _apply_revised_text(c, v)
            rescue_pool.append((fact, payoff, rescued))

    scored.sort(key=lambda x: x[0], reverse=True)
    rescue_pool.sort(key=lambda x: (x[0], x[1]), reverse=True)
    rescue_scored = [(payoff, c) for fact, payoff, c in rescue_pool]

    selected: List[Claim] = []
    payoff_scores: Dict[str, float] = {}

    if scored:
        selected, payoff_scores = _pick_from_scored(
            scored, prior, top_n, ensure_role_diversity, sim_threshold
        )

    # 正式池未满，或角色覆盖不足时，从条件带补入（强制 revised_text）
    need_more = len(selected) < top_n
    roles_have = {c.role for c in selected}
    roles_in_rescue = {c.role for _, c in rescue_scored}
    need_role = bool(roles_in_rescue - roles_have)
    if rescue_scored and (need_more or need_role or not selected):
        remain = min(rescue_top_n, top_n - len(selected)) if selected else min(rescue_top_n, top_n)
        # 允许为缺失角色至少再补
        if need_role:
            remain = max(remain, len(roles_in_rescue - roles_have))
        remain = max(0, min(remain, top_n - len(selected)))
        if remain > 0 or not selected:
            fill_n = remain if selected else min(rescue_top_n, top_n)
            extra, extra_scores = _pick_from_scored(
                rescue_scored,
                prior + selected,
                fill_n,
                ensure_role_diversity=True,
                sim_threshold=sim_threshold,
            )
            for c in extra:
                if c.id in payoff_scores:
                    continue
                selected.append(c)
                payoff_scores[c.id] = round(extra_scores[c.id] * 0.85, 4)
                if len(selected) >= top_n:
                    break

    if not selected:
        print(
            f"  [Payoff] 硬淘汰后无合格观点"
            f"（剔除 {hard_drop} 条，阈值 fact>={rescue_floor}）"
        )
        return [], {}

    selected.sort(key=lambda c: payoff_scores.get(c.id, 0.0), reverse=True)
    n_pass = sum(1 for c in selected if (verdict_by_id.get(c.id).score if verdict_by_id.get(c.id) else 0) >= min_fact_score)
    print(
        f"  [Payoff] 正式通过池 {len(scored)}，条件池 {len(rescue_scored)}，"
        f"入选 {len(selected)}（约 {n_pass} 条正式），角色={[c.role for c in selected]}"
    )
    return selected, payoff_scores


def deduplicate_claims_globally(
    claims: List[Claim],
    verdicts: List[FactVerdict],
    min_fact_score: float = _PASS_THRESHOLD,
    top_n: int = 12,
    ensure_role_diversity: bool = True,
    sim_threshold: float = _DEFAULT_SIM_THRESHOLD,
    rescue_floor: float = _DEFAULT_RESCUE_FLOOR,
) -> Tuple[List[Claim], Dict[str, float]]:
    """
    跨聚类全局去重 + 再筛选，供社论写作计划使用。
    """
    return select_top_claims(
        claims=claims,
        verdicts=verdicts,
        min_fact_score=min_fact_score,
        top_n=top_n,
        prior_selected=None,
        ensure_role_diversity=ensure_role_diversity,
        sim_threshold=sim_threshold,
        rescue_floor=rescue_floor,
        rescue_top_n=min(4, top_n),
    )
