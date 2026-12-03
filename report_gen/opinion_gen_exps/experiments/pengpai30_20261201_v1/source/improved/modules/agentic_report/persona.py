"""
话题相关 Persona 生成与互补选角。

流程（对应 Debate-to-Write 的 persona assignment）：
1. build_topic_personas：为 5 个专家骨架各生成一条议题先验主张（每 query 1 次 LLM）
2. select_complementary_roles：按证据密度 + 互补性选出 2–3 个角色
"""

from __future__ import annotations

import json
import re
from copy import deepcopy
from typing import Any, Dict, List, Optional, Set

from .roles import OPPOSING_AXES, PROPOSING_ROLES, select_proposing_roles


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


def _char_bigrams(text: str) -> Set[str]:
    s = re.sub(r"\s+", "", text or "")
    if len(s) < 2:
        return {s} if s else set()
    return {s[i : i + 2] for i in range(len(s) - 1)}


def _claim_similarity(a: str, b: str) -> float:
    """简易字符 bigram Jaccard，用于互补选角（不依赖 embedding）。"""
    sa, sb = _char_bigrams(a), _char_bigrams(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _compose_persona_prompt(role: Dict[str, Any]) -> str:
    topic_claim = (role.get("topic_claim") or "").strip()
    worldview = (role.get("worldview") or "").strip()
    parts = [
        role.get("system_message") or f"你是{role.get('name', '专家')}。",
        f"世界观偏见：{worldview}" if worldview else "",
    ]
    if topic_claim:
        parts.append(f"对本议题的先验主张：{topic_claim}")
        parts.append(
            "请基于证据提出观点；优先强化、细化或审慎修正上述主张，"
            "不要放弃该视角去重复其他专家的论点。"
        )
    return "\n".join(p for p in parts if p)


def _fallback_topic_claim(role: Dict[str, Any], query: str) -> str:
    """LLM 失败时的静态先验，仍带世界观，避免完全退回中立岗位描述。"""
    templates = {
        "regional_expert": f"在「{query}」上，制度约束与外部依赖可能比短期政策口号更能解释真实前景。",
        "political_expert": f"在「{query}」上，应优先检验政策议程是否可执行，而非把目标文本当成既成事实。",
        "economic_expert": f"在「{query}」上，应优先评估产业规模、投资回报与就业带动是否形成可持续增长路径。",
        "security_expert": f"在「{query}」上，应关注战略自主与外部博弈风险，警惕把经济合作直接等同于安全稳定。",
        "social_culture_expert": f"在「{query}」上，应关注教育、舆论与社会认同是否支撑人才与公众接受度。",
    }
    return templates.get(role["id"], f"从{role['name']}视角审视「{query}」。")


def build_topic_personas(
    llm: Any,
    query: str,
    evidence_preview: str = "",
) -> List[Dict[str, Any]]:
    """
    为每个专家骨架生成一条议题先验主张（topic_claim）。

    每个 query 只应调用一次，避免按角色/聚类重复付费。
    """
    skeletons = [deepcopy(r) for r in PROPOSING_ROLES]
    role_brief = "\n".join(
        f"- {r['id']}: {r['name']} | 世界观: {r['worldview']}" for r in skeletons
    )
    preview = (evidence_preview or "").strip()[:6000] or "（暂无证据摘要）"

    prompt = f"""主题：{query}

证据摘要（仅供判断该角色是否有话可说，不要编造证据外事实）：
{preview}

角色骨架：
{role_brief}

请为每个角色生成一条「议题先验主张」(topic_claim)，要求：
1. 只依据材料，给出可论证且范围明确的议题视角，不预设结论；
2. 必须紧扣本主题，具体、可被后续证据检验或修正；
3. 不同角色的主张必须互补或对立，不能高度相似；
4. 若证据明显不支持某角色视角，将该角色的 relevant 设为 false。

只返回 JSON：
{{
  "personas": [
    {{
      "id": "regional_expert",
      "topic_claim": "一句话先验主张",
      "relevant": true,
      "why_relevant": "简短理由"
    }}
  ]
}}
"""

    try:
        raw = llm.chat(prompt, temperature=0.4, system_message="你是多智能体角色编排员。")
        data = _extract_json(raw or "")
        by_id = {
            str(item.get("id", "")).strip(): item
            for item in data.get("personas", [])
            if isinstance(item, dict)
        }
    except Exception as exc:
        print(f"  [Persona] 动态生成失败，使用静态先验兜底：{exc}")
        by_id = {}

    personas: List[Dict[str, Any]] = []
    for role in skeletons:
        item = by_id.get(role["id"], {})
        topic_claim = str(item.get("topic_claim") or "").strip()
        if not topic_claim:
            topic_claim = _fallback_topic_claim(role, query)
        relevant = bool(item.get("relevant", True)) if item else True
        role["topic_claim"] = topic_claim
        role["relevant"] = relevant
        role["why_relevant"] = str(item.get("why_relevant") or "").strip()
        role["persona_prompt"] = _compose_persona_prompt(role)
        personas.append(role)
        flag = "✓" if relevant else "✗"
        print(f"  [Persona] {flag} {role['name']}: {topic_claim[:60]}{'…' if len(topic_claim) > 60 else ''}")

    return personas


def _preferred_pair_ids() -> List[str]:
    """证据中等时优先拉开 structure vs growth。"""
    return ["regional_expert", "economic_expert"]


def _pick_most_dissimilar(
    candidates: List[Dict[str, Any]],
    selected: List[Dict[str, Any]],
) -> Dict[str, Any]:
    if not selected:
        # 优先选 relevant 且有对立轴潜力的角色
        preferred = {r["id"] for r in candidates if r["id"] in _preferred_pair_ids()}
        for c in candidates:
            if c["id"] in preferred:
                return c
        return candidates[0]

    selected_axes = {s.get("axis") for s in selected}
    selected_claims = [s.get("topic_claim", "") for s in selected]

    def score(c: Dict[str, Any]) -> float:
        # 对立轴加分
        axis = c.get("axis")
        oppose = OPPOSING_AXES.get(axis, "")
        axis_bonus = 1.0 if oppose in selected_axes else 0.0
        # 与已选主张越不相似越好
        sims = [_claim_similarity(c.get("topic_claim", ""), sc) for sc in selected_claims]
        avg_sim = sum(sims) / len(sims) if sims else 0.0
        return axis_bonus - avg_sim

    return max(candidates, key=score)


def select_complementary_roles(
    personas: List[Dict[str, Any]],
    n_paragraphs: int,
    max_roles: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    按证据密度决定人数上限，再按互补性选角。

    段落数 → 上限人数（与旧逻辑一致）
    1-3 → 1；4-6 → 2；7-9 → 3；10-12 → 4；13+ → 5
    """
    n_cap = max(1, min(3, len(PROPOSING_ROLES), (n_paragraphs + 1) // 2))
    if max_roles is not None:
        n_cap = min(n_cap, max_roles)

    candidates = [p for p in personas if p.get("relevant", True)]
    if not candidates:
        # 全部被标为不相关时，退回证据密度截断
        fallback = select_proposing_roles(n_paragraphs)
        # 尽量把 persona 字段带回
        by_id = {p["id"]: p for p in personas}
        merged = []
        for r in fallback:
            full = deepcopy(by_id.get(r["id"], r))
            if "persona_prompt" not in full:
                full["persona_prompt"] = _compose_persona_prompt(full)
            merged.append(full)
        return merged

    selected: List[Dict[str, Any]] = []
    pool = list(candidates)
    for _ in range(min(n_cap, len(pool))):
        nxt = _pick_most_dissimilar(pool, selected)
        selected.append(nxt)
        pool = [p for p in pool if p["id"] != nxt["id"]]

    # 确保 persona_prompt 存在
    for role in selected:
        if not role.get("persona_prompt"):
            role["persona_prompt"] = _compose_persona_prompt(role)

    names = [r["name"] for r in selected]
    print(
        f"  [角色选择] 证据段落={n_paragraphs}，互补启用 {len(selected)} 个角色：{names}"
    )
    return selected


def build_evidence_preview(paragraphs: List[Dict[str, Any]], limit: int = 4) -> str:
    lines = []
    for p in paragraphs[:limit]:
        text = (p.get("text") or "").strip().replace("\n", " ")
        if text:
            lines.append(text[:160])
    return "\n".join(lines)
