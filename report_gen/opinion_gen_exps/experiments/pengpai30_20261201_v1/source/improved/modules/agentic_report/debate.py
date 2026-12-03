"""
多角色博弈模块：观点提出 → 反方质询 → 专家修订（可多轮）。
"""

import json
import re
from typing import Any, Dict, List, Optional, Tuple


def _strip_hallucinated_numbers(text: str, evidence_texts: List[str]) -> str:
    """
    从 explanation 中删除证据段落里找不到来源的具体数字表述。

    策略：
    - 用正则找出所有"数字+单位"模式（百分比、人数、金额等）
    - 若该数字在任何 evidence_text 中都找不到，则把包含该数字的子句替换为省略号
    - 不修改能在证据里找到的数字（如"1亿5000万"、"1万5000人"等）
    """
    combined_evidence = " ".join(evidence_texts)

    # 匹配中英文数字+单位的模式，如 30%、3000人、5000名、100个、80%
    number_pattern = re.compile(
        r'[\d,]+(?:\.\d+)?(?:%|％|人|名|个|项目|倍|亿|万|千|百|元|美元|新元)?'
    )

    def is_in_evidence(num_str: str) -> bool:
        # 去掉逗号做宽松匹配
        clean = num_str.replace(",", "")
        return clean in combined_evidence

    # 找出所有不在证据里的数字
    hallucinated_nums = set()
    for m in number_pattern.finditer(text):
        num = m.group()
        if len(num) >= 2 and not is_in_evidence(num):
            hallucinated_nums.add(num)

    if not hallucinated_nums:
        return text

    # 把包含幻觉数字的子句（以句号、逗号、分号为界）替换掉
    sentences = re.split(r'(?<=[。，；、！？])', text)
    cleaned = []
    for sent in sentences:
        has_hallucination = any(num in sent for num in hallucinated_nums)
        if not has_hallucination:
            cleaned.append(sent)
        # 有幻觉的子句直接丢弃，不替换占位符，保持行文简洁
    return "".join(cleaned).strip()

from .models import Claim, DebateMove, EvidenceRef
from .roles import CHALLENGER_ROLE, POLICY_REVIEWER_ROLE, PROPOSING_ROLES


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


def _format_paragraphs(paragraphs: List[Dict[str, Any]]) -> str:
    lines = []
    for i, p in enumerate(paragraphs, 1):
        pid = p.get("content_id") or p.get("id") or f"p{i}"
        text = (p.get("text") or "").strip()
        lines.append(f"[{pid}] {text}")
    return "\n".join(lines)


def _build_para_map(paragraphs: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """构建 paragraph_id → paragraph_dict 的快速查找表。"""
    para_map: Dict[str, Dict[str, Any]] = {}
    for i, p in enumerate(paragraphs, 1):
        pid = p.get("content_id") or p.get("id") or f"p{i}"
        para_map[pid] = p
    return para_map


def _resolve_evidence_refs(
    evidence_ids: List[str],
    para_map: Dict[str, Dict[str, Any]],
) -> List[EvidenceRef]:
    refs: List[EvidenceRef] = []
    for eid in evidence_ids:
        p = para_map.get(eid)
        if p:
            refs.append(
                EvidenceRef(
                    paragraph_id=eid,
                    article_id=p.get("article_id"),
                    text=(p.get("text") or "").strip()[:400],
                    score=float(p.get("score", 0.0)),
                )
            )
    return refs


class MultiRoleDebate:
    """
    多角色辩论编排器。

    流程（每个 cluster 独立运行）：
    1. propose_claims — 5 个专家角色各自提出 2-3 个观点
    2. challenge_and_revise（max_rounds 轮）：
       - 反方质询者 + 政策审查者提出挑战
       - 协调员根据挑战修订各观点
    """

    def __init__(self, llm: Any, max_rounds: int = 2, experiences=None) -> None:
        if experiences:
            from modules.expert_experience import ExperienceAwareLLM
            llm = ExperienceAwareLLM(llm, experiences)
        self.llm = llm
        self.max_rounds = max_rounds

    # ── 观点提出 ──────────────────────────────────────────────────────────

    def propose_claims(
        self,
        query: str,
        cluster_id: str,
        paragraphs: List[Dict[str, Any]],
        context_by_role: Optional[Dict[str, List[Dict[str, Any]]]] = None,
        roles: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Claim]:
        """
        roles : 动态传入的角色列表（可含 topic_claim / persona_prompt）；
                若为 None 则使用全部 PROPOSING_ROLES。
                建议通过 build_topic_personas + select_complementary_roles 计算后传入。
        """
        active_roles = roles if roles is not None else PROPOSING_ROLES
        para_map = _build_para_map(paragraphs)
        claims: List[Claim] = []

        for role in active_roles:
            role_context = paragraphs
            if context_by_role and role["id"] in context_by_role:
                role_context = context_by_role[role["id"]]
            evidence_text = _format_paragraphs(role_context)

            # 把前面角色已提出的观点标题列给当前角色，要求差异化
            existing_titles = [c.title + "：" + c.explanation for c in claims]
            diversity_section = ""
            if existing_titles:
                titles_text = "\n".join(f"- {t}" for t in existing_titles)
                diversity_section = f"""
已有观点（其他角色已提出，你必须避免重复，请从你的专业视角提出差异化的新观点）：
{titles_text}
"""

            topic_claim = (role.get("topic_claim") or "").strip()
            worldview = (role.get("worldview") or "").strip()
            persona_section = ""
            if worldview or topic_claim:
                persona_section = f"""
你的世界观偏见：{worldview or "（未指定）"}
你对本议题的先验主张：{topic_claim or "（未指定）"}
请优先从该主张的视角提出可被证据支撑的观点；可以审慎修正主张，但不要转向其他专家视角。
"""

            prompt = f"""你是{role["name"]}。请基于证据段落，围绕当前公共议题提出互补观点。

主题：{query}
聚类ID：{cluster_id}
你的分析目标：{role["goal"]}
{persona_section}{diversity_section}
证据段落：
{evidence_text}

请只返回 JSON，不要添加任何 markdown 或额外说明：
{{
  "claims": [
    {{
      "title": "观点标题（10-20字）",
      "explanation": "观点解释（50-150字）：用具体材料解释为什么主张成立，再说明真正影响结论的条件；禁止只抄条文或只罗列措施",
      "evidence_ids": ["对应证据段落ID"],
      "stance": "supportive 或 cautious 或 critical",
      "confidence": 0.0
    }}
  ]
}}

要求：
1. 提出 2-3 个观点，每个观点必须引用至少一个 evidence_ids，confidence 为 0-1。
2. 每个观点必须体现你作为{role["name"]}的世界观与议题先验主张，不得与已有观点重复或高度相似。
3. 如果证据不足以支撑某个维度，宁可少提观点，不要编造。
4. 【严格禁止】explanation 中不得出现证据段落里没有的具体数字、百分比、统计数据、机构合作名称或企业案例；所有细节必须能在 evidence_ids 对应的段落原文中找到。"""

            system_message = role.get("persona_prompt") or role["system_message"]
            raw = self.llm.chat(prompt, temperature=0.3, system_message=system_message)
            try:
                data = _extract_json(raw or "")
                evidence_texts = [p.get("text", "") for p in role_context]
                for idx, item in enumerate(data.get("claims", []), 1):
                    evidence_ids = [str(x) for x in item.get("evidence_ids", [])]
                    raw_explanation = str(item.get("explanation", "")).strip()
                    # 代码级清洗：删除证据里找不到来源的具体数字
                    clean_explanation = _strip_hallucinated_numbers(raw_explanation, evidence_texts)
                    claims.append(
                        Claim(
                            id=f"{cluster_id}_{role['id']}_{idx}",
                            cluster_id=cluster_id,
                            role=role["id"],
                            title=str(item.get("title", "")).strip(),
                            explanation=clean_explanation or raw_explanation,
                            evidence_refs=_resolve_evidence_refs(evidence_ids, para_map),
                            stance=str(item.get("stance", "neutral")).strip(),
                            confidence=float(item.get("confidence", 0.5) or 0.5),
                        )
                    )
            except Exception:
                continue

        return [c for c in claims if c.title and c.explanation]

    # ── 质询与修订 ────────────────────────────────────────────────────────

    def challenge_and_revise(
        self,
        query: str,
        claims: List[Claim],
        paragraphs: List[Dict[str, Any]],
    ) -> Tuple[List[Claim], List[DebateMove]]:
        """
        运行 max_rounds 轮：反方质询 → 专家修订。

        返回 (修订后观点列表, 所有 DebateMove 列表)
        """
        moves: List[DebateMove] = []
        current_claims = list(claims)

        for round_id in range(1, self.max_rounds + 1):
            challenge_texts, challenge_moves = self._challenge(query, current_claims, paragraphs, round_id)
            moves.extend(challenge_moves)

            revised_claims, revise_moves = self._revise(query, current_claims, challenge_texts, round_id, paragraphs=paragraphs)
            moves.extend(revise_moves)
            current_claims = revised_claims

        return current_claims, moves

    def _challenge(
        self,
        query: str,
        claims: List[Claim],
        paragraphs: List[Dict[str, Any]],
        round_id: int,
    ) -> Tuple[List[str], List[DebateMove]]:
        """反方质询者 + 政策审查者分别提出挑战。"""
        claims_text = "\n".join(
            f"- ID: {c.id}\n  角色: {c.role}\n  标题: {c.title}\n  解释: {c.explanation}"
            for c in claims
        )
        evidence_text = _format_paragraphs(paragraphs)
        all_challenges: List[str] = []
        moves: List[DebateMove] = []

        for questioner in [CHALLENGER_ROLE, POLICY_REVIEWER_ROLE]:
            prompt = f"""你是{questioner["name"]}。请审查以下观点是否存在证据不足、逻辑跳跃、概念偷换、立场偏差或政策执行风险。

主题：{query}

待审观点（第 {round_id} 轮）：
{claims_text}

原始证据：
{evidence_text}

请只返回 JSON，每条质询须明确指出针对哪个观点ID：
{{
  "challenges": [
    "针对 <观点ID>：<具体问题描述>"
  ]
}}"""
            raw = self.llm.chat(prompt, temperature=0.2, system_message=questioner["system_message"])
            try:
                data = _extract_json(raw or "")
                ch_list = [str(x).strip() for x in data.get("challenges", []) if str(x).strip()]
                all_challenges.extend(ch_list)
                for ch in ch_list:
                    moves.append(
                        DebateMove(
                            round_id=round_id,
                            role=questioner["id"],
                            action="challenge",
                            content=ch,
                        )
                    )
            except Exception:
                pass

        return all_challenges, moves

    def _revise(
        self,
        query: str,
        claims: List[Claim],
        challenges: List[str],
        round_id: int,
        paragraphs: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[List[Claim], List[DebateMove]]:
        """协调员根据质询修订各观点的 explanation（保留 id、role 等元信息）。"""
        if not challenges:
            return claims, []

        claims_text = "\n".join(
            f"- ID: {c.id}\n  标题: {c.title}\n  解释: {c.explanation}\n  信心: {c.confidence}"
            for c in claims
        )
        challenges_text = "\n".join(f"- {ch}" for ch in challenges)

        prompt = f"""你是社论协调员。请根据反方质询意见，对各观点进行必要修订，使表述更稳健、更有依据。

主题：{query}

当前观点（第 {round_id} 轮）：
{claims_text}

原始证据（质询不是事实，不得仅因质询凭空添加条件）：
{_format_paragraphs(paragraphs or [])}

反方质询：
{challenges_text}

请只返回 JSON，列出需要修订的观点（未受影响的观点无需列出）：
{{
  "revisions": [
    {{
      "claim_id": "原观点ID",
      "revised_explanation": "修订后的观点解释（若无需修订则与原文相同）",
      "revised_confidence": 0.0,
      "revised_title": "与修订解释一致的标题，10-20字",
      "evidence_ids": ["修订内容实际对应的证据ID"]
    }}
  ]
}}"""
        raw = self.llm.chat(prompt, temperature=0.2, system_message="你是社论观点协调员，负责整合质询意见修订观点。")
        moves: List[DebateMove] = []
        claim_by_id = {c.id: c for c in claims}

        try:
            data = _extract_json(raw or "")
            for rev in data.get("revisions", []):
                cid = str(rev.get("claim_id", ""))
                if cid in claim_by_id:
                    new_exp = str(rev.get("revised_explanation", "")).strip()
                    new_conf = float(rev.get("revised_confidence", claim_by_id[cid].confidence) or 0.5)
                    if new_exp:
                        claim_by_id[cid].explanation = new_exp
                        claim_by_id[cid].confidence = new_conf
                        new_title = str(rev.get("revised_title", "")).strip()
                        if new_title: claim_by_id[cid].title = new_title
                        new_ids = rev.get("evidence_ids", [])
                        if isinstance(new_ids, list) and new_ids:
                            claim_by_id[cid].evidence_refs = _resolve_evidence_refs([str(x) for x in new_ids], _build_para_map(paragraphs or []))
                    moves.append(
                        DebateMove(
                            round_id=round_id,
                            role="coordinator",
                            action="revise",
                            content=new_exp[:200],
                            target_claim_id=cid,
                        )
                    )
        except Exception:
            pass

        return list(claim_by_id.values()), moves
