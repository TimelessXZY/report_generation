#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""观点 markdown 审阅：落盘、等待确认、回读。"""

import re
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional

if TYPE_CHECKING:
    from modules.agentic_report.models import GameResult

from modules.retrieval_artifacts import (
    DEFAULT_PARAGRAPHS_PER_CLUSTER,
    format_paragraph_markdown,
    get_cluster_paragraphs_for_markdown,
)

from .formatter import ArgumentFormatter
from .models import ReviewSession


def _safe_query(query: str) -> str:
    safe = re.sub(r"[^\w\s-]", "", query or "").strip()[:40]
    return re.sub(r"[\s]+", "_", safe) or "query"


def _safe_report_style(report_style: str) -> str:
    value = (report_style or "").strip().lower()
    if value in {"shelun", "gongwen"}:
        return value
    return "unknown"


def default_arguments_markdown_path(
    query: str,
    report_style: str,
    base_dir: Optional[Path] = None,
) -> Path:
    """生成观点 markdown 默认路径。"""
    if base_dir is None:
        project_root = Path(__file__).resolve().parent.parent.parent
        base_dir = project_root / "review_arguements"
    base_dir = Path(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"arguments_{_safe_query(query)}_{_safe_report_style(report_style)}_{timestamp}.md"
    return base_dir / filename


def save_arguments_markdown(
    session: ReviewSession,
    path: Optional[Path] = None,
    cluster_results: Optional[dict] = None,
    max_paragraphs_per_cluster: int = DEFAULT_PARAGRAPHS_PER_CLUSTER,
) -> Path:
    """将 LLM 生成的观点写入 markdown 文件供专家编辑。"""
    out = Path(path) if path else default_arguments_markdown_path(session.query, session.report_style)
    out.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# 专家观点审阅文件",
        "",
        f"- 查询: {session.query}",
        f"- 报告类型: {session.report_style}",
        f"- 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "请直接编辑每个聚类下的“观点内容”部分，保留 BEGIN/END 标记与聚类 ID 不变。",
        "",
    ]

    if session.stats.get("top_articles_dir"):
        lines.append(f"- 相关文章目录: {session.stats['top_articles_dir']}")
        lines.append("")

    for cluster in session.clusters:
        summary = ArgumentFormatter.cluster_to_summary(cluster).strip()
        lines.extend(
            [
                f"<!-- BEGIN_CLUSTER:{cluster.cluster_id} -->",
                f"## 聚类ID: {cluster.cluster_id}",
                "",
                "### 观点内容（可编辑）",
                summary,
                "",
            ]
        )

        if cluster_results:
            paragraphs = get_cluster_paragraphs_for_markdown(
                cluster_results,
                cluster.cluster_id,
                max_items=max_paragraphs_per_cluster,
            )
            lines.append("### 相关段落（检索/聚类证据，只读）")
            lines.append("")
            lines.extend(format_paragraph_markdown(paragraphs))

        lines.extend(
            [
                f"<!-- END_CLUSTER:{cluster.cluster_id} -->",
                "",
            ]
        )

    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def save_arguments_markdown_from_summaries(
    query: str,
    report_style: str,
    cluster_results: dict,
    summaries: Dict[str, str],
    path: Optional[Path] = None,
    stats: Optional[dict] = None,
    max_paragraphs_per_cluster: int = DEFAULT_PARAGRAPHS_PER_CLUSTER,
) -> Path:
    """无专家审阅流程时，将聚类论点与相关段落写入观点 markdown。"""
    out = Path(path) if path else default_arguments_markdown_path(query, report_style)
    out.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# 聚类观点与相关段落",
        "",
        f"- 查询: {query}",
        f"- 报告类型: {report_style}",
        f"- 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]
    if stats and stats.get("top_articles_dir"):
        lines.append(f"- 相关文章目录: {stats['top_articles_dir']}")
        lines.append("")

    for cluster_id, summary in summaries.items():
        lines.extend(
            [
                f"<!-- BEGIN_CLUSTER:{cluster_id} -->",
                f"## 聚类ID: {cluster_id}",
                "",
                "### 观点内容",
                summary.strip(),
                "",
            ]
        )
        paragraphs = get_cluster_paragraphs_for_markdown(
            cluster_results,
            cluster_id,
            max_items=max_paragraphs_per_cluster,
        )
        lines.append("### 相关段落（检索/聚类证据）")
        lines.append("")
        lines.extend(format_paragraph_markdown(paragraphs))
        lines.extend(
            [
                f"<!-- END_CLUSTER:{cluster_id} -->",
                "",
            ]
        )

    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"观点与段落证据已写入: {out}")
    return out


def save_arguments_markdown_from_game_result(
    query: str,
    report_style: str,
    game_result: "GameResult",
    cluster_results: Optional[dict] = None,
    path: Optional[Path] = None,
    stats: Optional[dict] = None,
    max_paragraphs_per_cluster: int = DEFAULT_PARAGRAPHS_PER_CLUSTER,
) -> Path:
    """
    将 Agentic v2 GameResult 完整写入观点 markdown，包含：
      - 聚类观点摘要
      - 每条 Claim 的角色 / 立场 / 证据引用 / payoff 得分
      - 事实裁判结论（supported / score / issues / 修订建议）
      - 本聚类内的博弈质询与修订摘要
      - 原始检索段落（只读）
    """
    from modules.agentic_report.payoff import score_claim  # 延迟导入避免循环依赖

    out = Path(path) if path else default_arguments_markdown_path(query, report_style)
    out.parent.mkdir(parents=True, exist_ok=True)

    # 构建辅助索引
    verdict_by_claim: Dict[str, object] = {v.claim_id: v for v in game_result.fact_verdicts}
    claims_by_cluster: Dict[str, list] = {}
    for c in game_result.claims:
        claims_by_cluster.setdefault(c.cluster_id, []).append(c)

    # 质询 & 修订动作按 cluster 归组（target_claim_id 前缀匹配）
    moves_by_cluster: Dict[str, list] = {}
    for m in game_result.debate_moves:
        # cluster_id 编码在 claim_id 前缀中，如 "cluster_0_regional_expert_1"
        cid = None
        if m.target_claim_id:
            parts = m.target_claim_id.split("_")
            if len(parts) >= 2:
                cid = "_".join(parts[:2])  # e.g. "cluster_0"
        if cid is None:
            # 无法定位时放入 "__global__"
            cid = "__global__"
        moves_by_cluster.setdefault(cid, []).append(m)

    # 角色中文名映射
    role_names = {
        "regional_expert": "区域国别专家",
        "political_expert": "政治制度专家",
        "economic_expert": "经济产业专家",
        "security_expert": "安全与地缘专家",
        "social_culture_expert": "社会文化专家",
        "challenger": "反方质询者",
        "policy_reviewer": "政策可行性审查者",
        "coordinator": "总协调员",
    }
    stance_labels = {
        "supportive": "✅ 支持",
        "cautious": "⚠️ 审慎",
        "critical": "❌ 批评",
        "neutral": "➖ 中性",
    }

    lines = [
        "# Agentic v2 多角色博弈观点审阅",
        "",
        f"- **查询**: {query}",
        f"- **报告类型**: {report_style}",
        f"- **生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **参与角色**: 区域、政治、经济、安全、社会文化专家 ＋ 反方质询 ＋ 政策审查 ＋ 事实裁判",
        "",
        "> 说明：每条观点包含来源角色、立场、证据引用、事实裁判结论和 payoff 综合得分。",
        "",
        "---",
        "",
    ]

    if stats and stats.get("top_articles_dir"):
        lines.append(f"- **相关文章目录**: {stats['top_articles_dir']}")
        lines.append("")

    for fc in game_result.final_clusters:
        cluster_id = fc["id"]
        summary = fc.get("summary", "").strip()
        cluster_claims = claims_by_cluster.get(cluster_id, [])
        cluster_moves = moves_by_cluster.get(cluster_id, [])

        lines.extend([
            f"<!-- BEGIN_CLUSTER:{cluster_id} -->",
            f"## 聚类 {cluster_id}",
            "",
            "### 观点摘要（可编辑）",
            summary,
            "",
        ])

        # ── 各 Claim 详情 ──────────────────────────────────────────
        if cluster_claims:
            lines.append("### 观点详情")
            lines.append("")
            for idx, claim in enumerate(cluster_claims, 1):
                verdict = verdict_by_claim.get(claim.id)
                payoff = score_claim(claim, verdict)  # type: ignore[arg-type]
                role_label = role_names.get(claim.role, claim.role)
                stance_label = stance_labels.get(claim.stance, claim.stance)

                lines.extend([
                    f"#### 观点 {idx}：{claim.title}",
                    "",
                    f"| 属性 | 值 |",
                    f"|------|-----|",
                    f"| 来源角色 | {role_label} |",
                    f"| 立场 | {stance_label} |",
                    f"| LLM 自评信心 | {claim.confidence:.2f} |",
                    f"| Payoff 综合得分 | **{payoff:.3f}** |",
                    "",
                    f"**解释**：{claim.explanation}",
                    "",
                ])

                # 证据引用
                if claim.evidence_refs:
                    lines.append("**支撑证据**：")
                    lines.append("")
                    for eref in claim.evidence_refs[:4]:
                        pid = eref.paragraph_id
                        snippet = eref.text[:120].replace("\n", " ")
                        lines.append(f"- `[{pid}]` {snippet}…")
                    lines.append("")

                # 事实裁判（双裁判零和）
                if verdict:
                    supported_icon = "✅" if verdict.supported else "❌"  # type: ignore[union-attr]
                    band = getattr(verdict, "band", None) or ("pass" if verdict.supported else "reject")  # type: ignore[union-attr]
                    band_label = {"pass": "正式通过", "conditional": "条件通过", "reject": "淘汰"}.get(
                        band, str(band)
                    )
                    lines.extend([
                        "**事实裁判（双裁判零和）**：",
                        "",
                        f"| 项目 | 结果 |",
                        f"|------|------|",
                        f"| 判定带 | {band_label} |",
                        f"| 是否支持 | {supported_icon} {'支持' if verdict.supported else '不支持'} |",  # type: ignore[union-attr]
                        f"| 综合支持强度 S | {verdict.score:.3f} |",  # type: ignore[union-attr]
                    ])
                    sa = getattr(verdict, "judge_a_support", None)
                    sb = getattr(verdict, "judge_b_support", None)
                    if sa is not None and sb is not None:
                        lines.append(f"| 裁判A支持分 Sa | {sa:.1f}/10 |")
                        lines.append(f"| 裁判B支持分 Sb | {sb:.1f}/10 |")
                    issues = verdict.issues or []  # type: ignore[union-attr]
                    if issues:
                        # 跳过汇总行已在表格外展示时，仍列出前几条问题
                        issue_show = [x for x in issues if not str(x).startswith("[零和汇总]")][:3]
                        if issue_show:
                            lines.append(f"| 问题 | {'; '.join(issue_show)} |")
                    lines.append("")
                    if verdict.revised_text:  # type: ignore[union-attr]
                        lines.extend([
                            "> **裁判修订建议**：",
                            f"> {verdict.revised_text}",  # type: ignore[union-attr]
                            "",
                        ])

                lines.append("---")
                lines.append("")

        # ── 博弈过程摘要（质询 & 修订） ────────────────────────────
        challenge_moves = [m for m in cluster_moves if m.action == "challenge"]
        revise_moves = [m for m in cluster_moves if m.action == "revise"]

        if challenge_moves or revise_moves:
            lines.append("### 博弈过程摘要")
            lines.append("")

            if challenge_moves:
                lines.append("**反方质询**：")
                lines.append("")
                for m in challenge_moves[:5]:
                    excerpt = m.content[:200].replace("\n", " ")
                    lines.append(f"- （第{m.round_id}轮）{excerpt}…")
                lines.append("")

            if revise_moves:
                lines.append("**专家修订回应**：")
                lines.append("")
                for m in revise_moves[:3]:
                    excerpt = m.content[:200].replace("\n", " ")
                    lines.append(f"- （第{m.round_id}轮）{excerpt}…")
                lines.append("")

        # ── 原始检索段落（只读） ───────────────────────────────────
        if cluster_results:
            paragraphs = get_cluster_paragraphs_for_markdown(
                cluster_results,
                cluster_id,
                max_items=max_paragraphs_per_cluster,
            )
            if paragraphs:
                lines.append("### 相关段落（检索/聚类证据，只读）")
                lines.append("")
                lines.extend(format_paragraph_markdown(paragraphs))

        lines.extend([
            f"<!-- END_CLUSTER:{cluster_id} -->",
            "",
        ])

    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Agentic v2 观点审阅文档已写入: {out}")
    return out


def wait_for_markdown_confirmation(markdown_path: Path) -> None:
    """阻塞等待用户确认是否完成编辑。"""
    print(f"\n观点 markdown 已生成: {markdown_path}")
    print("请先编辑该文件，然后确认是否完成观点编辑。")

    while True:
        answer = input("是否已经完成观点编辑？(yes/no): ").strip().lower()
        if answer in {"yes", "y"}:
            return
        if answer in {"no", "n"}:
            print("收到 no，将继续等待。请完成编辑后输入 yes。")
            continue
        print("仅支持 yes/no，请重新输入。")


def read_cluster_summaries_from_markdown(markdown_path: Path) -> Dict[str, str]:
    """从专家编辑后的 markdown 中提取 cluster_id -> summary。"""
    text = Path(markdown_path).read_text(encoding="utf-8")
    pattern = re.compile(
        r"<!--\s*BEGIN_CLUSTER:(?P<cid>[^\s>]+)\s*-->\s*"
        r"(?P<body>.*?)"
        r"<!--\s*END_CLUSTER:(?P=cid)\s*-->",
        re.DOTALL,
    )

    summaries: Dict[str, str] = {}
    for match in pattern.finditer(text):
        cid = match.group("cid").strip()
        body = match.group("body")
        content = body.strip()
        for marker in ("### 观点内容（可编辑）", "### 观点内容"):
            if marker in body:
                content = body.split(marker, 1)[1].strip()
                break
        if "### 相关段落" in content:
            content = content.split("### 相关段落", 1)[0].strip()
        if content:
            summaries[cid] = content
    return summaries
