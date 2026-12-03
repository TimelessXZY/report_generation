"""
Agentic 报告生成总编排入口（v2）。

流程：
    ES 检索结果
        ↓
    Agentic RAG：按角色构建上下文
        ↓
    Persona：按 query 生成议题先验 + 按证据密度互补选角
        ↓
    MultiRoleDebate.propose_claims（选中专家各提 2-3 观点）
        ↓
    MultiRoleDebate.challenge_and_revise（反方+政策审查，2 轮）
        ↓
    FactJudge.judge_claims（双裁判零和：支持/质疑独立打分 → voting 聚合）
        ↓
    payoff.select_top_claims（S≥0.55 通过 / 0.40–0.55 条件 / <0.40 淘汰）
        ↓
    EditorialRhetoricPlanner.build_cluster_summary（聚类摘要）
        ↓
    EditorialRhetoricPlanner.build_editorial_plan（社论写作计划）
        ↓
    GameResult（供 PlanWriteAgent 消费）
"""

from typing import Any, Dict, List, Optional

from .debate import MultiRoleDebate
from .fact_judge import FactJudge
from .models import Claim, DebateMove, FactVerdict, GameResult
from .payoff import deduplicate_claims_globally, select_top_claims
from .persona import build_evidence_preview, build_topic_personas, select_complementary_roles
from .rag_context import build_role_context
from .rhetoric import EditorialRhetoricPlanner
from .roles import AGENT_ROLES


def _cluster_paragraphs(
    cluster_results: Dict[str, Any],
    cluster_id: str,
    limit: int = 6,
) -> List[Dict[str, Any]]:
    paras = cluster_results.get("clusters", {}).get(cluster_id, [])
    return paras[:limit]


def run_agentic_report_game(
    query: str,
    report_style: str,
    cluster_results: Dict[str, Any],
    llm: Any,
    retrieved_articles: Optional[List[Dict[str, Any]]] = None,
    load_prompt_func: Optional[Any] = None,
    debate_rounds: int = 2,
    progress: Optional[Any] = None,
    experience_db: Optional[str] = None,
    experience_scope: str = 'report_generate',
) -> GameResult:
    """
    运行多角色博弈并返回 GameResult。

    参数
    ----
    query             : 用户检索问题
    report_style      : 'shelun' 或 'gongwen'
    cluster_results   : 聚类结果（来自 TweetClustering）
    llm               : LLM 实例
    retrieved_articles: 辅助文章列表（Agentic RAG 扩展用）
    load_prompt_func  : prompts/ 目录加载函数（暂未使用，预留接口）
    debate_rounds     : 博弈轮数，默认 2
    """
    notify = progress or (lambda message: None)
    cluster_ids = list(cluster_results.get("representative_samples", {}).keys())
    if not cluster_ids:
        cluster_ids = list(cluster_results.get("clusters", {}).keys())

    clusters_dict = {cid: _cluster_paragraphs(cluster_results, cid) for cid in cluster_ids}
    context_by_role = build_role_context(
        query=query,
        clusters=clusters_dict,
        retrieved_articles=retrieved_articles or [],
        roles=AGENT_ROLES,
    )

    experiences = []
    if experience_db:
        from modules.expert_experience import ExperienceStore
        experiences = ExperienceStore(experience_db).retrieve(query, experience_scope)
        notify(f"已加载 {len(experiences)} 条专家交互经验")
    debate = MultiRoleDebate(llm=llm, max_rounds=debate_rounds, experiences=experiences)
    judge = FactJudge(llm=llm, progress=notify)
    planner = EditorialRhetoricPlanner(llm=llm)

    # 每个 query 只生成一次话题相关 Persona（方案 A）
    preview_paras: List[Dict[str, Any]] = []
    for cid in cluster_ids:
        preview_paras.extend(clusters_dict.get(cid, [])[:2])
    print("  [Agentic v2] 生成话题相关 Persona（议题先验主张）…")
    topic_personas = build_topic_personas(
        llm=llm,
        query=query,
        evidence_preview=build_evidence_preview(preview_paras, limit=6),
    )

    all_claims: List[Claim] = []
    all_moves: List[DebateMove] = []
    all_verdicts: List[FactVerdict] = []
    all_challenges: List[str] = []
    cluster_summaries: Dict[str, str] = {}
    final_clusters: List[Dict[str, Any]] = []

    for cluster_id in cluster_ids:
        notify(f"聚类 {cluster_id}：专家提出观点并进行质询与修订…")
        paragraphs = clusters_dict.get(cluster_id, [])
        if not paragraphs:
            continue

        active_roles = select_complementary_roles(
            personas=topic_personas,
            n_paragraphs=len(paragraphs),
        )
        print(f"  [Agentic v2] cluster={cluster_id}：提出观点…")
        claims = debate.propose_claims(
            query=query,
            cluster_id=cluster_id,
            paragraphs=paragraphs,
            context_by_role=context_by_role,
            roles=active_roles,
        )
        if not claims:
            continue

        print(f"  [Agentic v2] cluster={cluster_id}：质询与修订（{debate_rounds} 轮）…")
        revised_claims, moves = debate.challenge_and_revise(
            query=query,
            claims=claims,
            paragraphs=paragraphs,
        )
        all_moves.extend(moves)

        # 收集本轮质询文本（供事实裁判参考）
        notify(f"聚类 {cluster_id}：正在进行双裁判事实核验…")
        cluster_challenges = [m.content for m in moves if m.action == "challenge"]
        all_challenges.extend(cluster_challenges)

        print(f"  [Agentic v2] cluster={cluster_id}：事实核验…")
        verdicts = judge.judge_claims(
            query=query,
            claims=revised_claims,
            debate_challenges=cluster_challenges,
        )
        all_verdicts.extend(verdicts)

        selected, payoff_scores = select_top_claims(
            claims=revised_claims,
            verdicts=verdicts,
            min_fact_score=0.55,
            top_n=4,
            prior_selected=all_claims,
            ensure_role_diversity=True,
            rescue_floor=0.40,
        )
        if not selected:
            print(f"  [Agentic v2] cluster={cluster_id}：无合格观点，跳过摘要生成")
            continue

        all_claims.extend(selected)

        print(f"  [Agentic v2] cluster={cluster_id}：生成聚类摘要…")
        summary = planner.build_cluster_summary(
            query=query,
            cluster_id=cluster_id,
            claims=selected,
            verdicts=verdicts,
            challenges=cluster_challenges,
            payoff_scores=payoff_scores,
        )
        cluster_summaries[cluster_id] = summary

        sample_payload = [
            {
                "id": p.get("id", ""),
                "content_id": p.get("content_id", p.get("id", "")),
                "text": p.get("text", ""),
                "article_id": p.get("article_id"),
                "regions": p.get("regions"),
                "elements": p.get("elements"),
            }
            for p in paragraphs[:5]
        ]
        final_clusters.append(
            {"id": cluster_id, "summary": summary, "tweets": sample_payload}
        )

    # 跨聚类去重：避免「依赖全球市场」等标题在多个聚类重复出现
    print("  [Agentic v2] 跨聚类观点去重与角色再平衡…")
    all_claims, payoff_scores_all = deduplicate_claims_globally(
        claims=all_claims,
        verdicts=all_verdicts,
        min_fact_score=0.55,
        top_n=12,
        ensure_role_diversity=True,
        rescue_floor=0.40,
    )

    print("  [Agentic v2] 生成跨聚类社论写作计划…")
    notify("观点筛选完成，正在生成全篇内容规划…")
    editorial_plan = planner.build_editorial_plan(
        query=query,
        report_style=report_style,
        cluster_summaries=cluster_summaries,
        all_claims=all_claims,
        payoff_scores=payoff_scores_all,
    )

    return GameResult(
        claims=all_claims,
        debate_moves=all_moves,
        fact_verdicts=all_verdicts,
        final_clusters=final_clusters,
        editorial_plan=editorial_plan,
    )
