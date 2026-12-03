"""
社论修辞规划模块。

负责两件事：
1. build_cluster_summary  — 将聚类中的高分观点整合为一段摘要，交给 PlanWriteAgent
2. build_editorial_plan   — 跨聚类生成社论级写作计划（可替代 PlanWriteAgent._build_plan）
"""

import json
import re
from typing import Any, Dict, List, Optional

from .models import Claim, FactVerdict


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


def _format_claims_for_prompt(
    claims: List[Claim],
    verdicts: List[FactVerdict],
    payoff_scores: Dict[str, float],
) -> str:
    verdict_by_id = {v.claim_id: v for v in verdicts}
    lines = []
    for c in claims:
        v = verdict_by_id.get(c.id)
        effective = (v.revised_text if v and v.revised_text else c.explanation)
        score_str = f"{payoff_scores.get(c.id, 0.0):.2f}"
        lines.append(
            f"- [{c.role}] {c.title}（综合分 {score_str}）\n"
            f"  {effective}"
        )
    return "\n".join(lines)


class EditorialRhetoricPlanner:
    """
    社论修辞规划器。

    对应内容规划结构：
    事件切入 → 事实铺陈 → 分析展开 → 问题张力 → 路径回应 → 收束展望
    """

    def __init__(self, llm: Any) -> None:
        self.llm = llm

    # ── 单聚类摘要 ────────────────────────────────────────────────────────

    def build_cluster_summary(
        self,
        query: str,
        cluster_id: str,
        claims: List[Claim],
        verdicts: List[FactVerdict],
        challenges: List[str],
        payoff_scores: Dict[str, float],
    ) -> str:
        """将单个聚类的多角色观点整合为一段适合社论引用的摘要。"""
        claims_text = _format_claims_for_prompt(claims, verdicts, payoff_scores)
        challenges_text = "\n".join(f"- {ch}" for ch in challenges[:5]) if challenges else "（无）"

        prompt = f"""你是社论观点编辑。请把多角色观点、反方质询和事实裁判结果整合为一个聚类观点总结，供后续社论写作使用。

主题：{query}
聚类ID：{cluster_id}

高分观点（已经过事实核验与修订）：
{claims_text}

反方质询（已在修订中考虑）：
{challenges_text}

要求：
1. 输出中文 markdown 段落，不要输出 JSON。
2. 结构：共同主题 → 主要论点（附证据依据）→ 风险与限制。
3. 表述稳健，不写无证据支撑的判断，不用宣传口号。
4. 这里只整理内容和事实边界，不模仿媒体文风；250-400 字。"""

        return self.llm.chat(prompt, temperature=0.2, system_message="你是社论观点编辑。") or ""

    # ── 跨聚类社论写作计划 ────────────────────────────────────────────────

    def build_editorial_plan(
        self,
        query: str,
        report_style: str,
        cluster_summaries: Dict[str, str],
        all_claims: List[Claim],
        payoff_scores: Dict[str, float],
    ) -> Dict[str, Any]:
        """
        生成与 PlanWriteAgent 兼容的写作计划 JSON。

        返回格式：
        {
          "title_hint": "社论：……",
          "global_thesis": "全文核心主旨",
          "sections": [{"id", "name", "goal", "key_points", "related_cluster_ids"}]
        }
        """
        summaries_text = "\n\n".join(
            f"【{cid}】\n{summary}" for cid, summary in cluster_summaries.items()
        )

        shelun_constraint = ""
        if report_style == "shelun":
            shelun_constraint = """
额外约束（社论风格）：
- title_hint 为简明议题标题，不强加媒体标题格式
- sections 数量严格为 6 个，对应：切入段、事实铺陈、分析展开、问题张力、路径回应、收束展望
- 每个 section 的 goal 须说明该段功能和事实边界，不新增来源外事实
- 理性克制，不用大陆官媒口号和排比套语"""

        prompt = f"""你是内容规划编辑。最终表达交由文风控制器完成，此处只规划事实、论证与段落功能。请基于以下经过多角色博弈、事实核验后的聚类观点，生成社论写作计划。

主题：{query}

聚类观点摘要：
{summaries_text}
{shelun_constraint}

请只返回 JSON（不要添加任何额外文本）：
{{
  "title_hint": "建议标题",
  "global_thesis": "全文核心主旨（1-2句）",
  "sections": [
    {{
      "id": "section_1",
      "name": "章节名",
      "goal": "章节评论功能",
      "key_points": ["要点1", "要点2"],
      "related_cluster_ids": ["cluster_0"]
    }}
  ]
}}"""

        raw = self.llm.chat(prompt, temperature=0.2, system_message="你是社论主编，负责写作规划。")
        try:
            plan = _extract_json(raw or "")
            if plan.get("sections"):
                return plan
        except Exception:
            pass

        # 降级：返回最小计划
        cluster_ids = list(cluster_summaries.keys())
        return {
            "title_hint": f"社论：关于{query}的分析",
            "global_thesis": f"本文分析{query}的多维影响。",
            "sections": [
                {"id": "section_1", "name": "事件切入", "goal": "切入议题", "key_points": [], "related_cluster_ids": cluster_ids[:1]},
                {"id": "section_2", "name": "事实铺陈", "goal": "陈述背景", "key_points": [], "related_cluster_ids": cluster_ids},
                {"id": "section_3", "name": "分析展开", "goal": "深层分析", "key_points": [], "related_cluster_ids": cluster_ids},
                {"id": "section_4", "name": "问题张力", "goal": "揭示矛盾", "key_points": [], "related_cluster_ids": cluster_ids},
                {"id": "section_5", "name": "路径回应", "goal": "提出回应", "key_points": [], "related_cluster_ids": cluster_ids},
                {"id": "section_6", "name": "收束展望", "goal": "收束全文", "key_points": [], "related_cluster_ids": cluster_ids[:1]},
            ],
        }
