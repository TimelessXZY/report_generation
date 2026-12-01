#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""将结构化审阅结果转为下游报告模块可用的 clusters 列表。"""

from typing import Any, Dict, List

from .models import (
    DIMENSION_ORDER,
    DIMENSION_TITLES,
    ClusterArgumentReview,
    EvidenceItem,
    ReviewSession,
    Viewpoint,
)


class ArgumentFormatter:
    """格式化论点审阅结果为 markdown 摘要与 clusters 结构。"""

    @staticmethod
    def format_evidence_line(item: EvidenceItem) -> str:
        text = (item.text or "").strip()
        if item.tweet_ref is not None:
            return f"{text}（段落 {item.tweet_ref}）"
        return text

    @classmethod
    def viewpoint_to_markdown(cls, vp: Viewpoint, index: int, label: str = "要点") -> str:
        lines = [f"#### **{label}{index}：{vp.title}**"]
        if vp.explanation:
            lines.append(f"- **解释**：{vp.explanation}")
        if vp.evidence:
            parts = [cls.format_evidence_line(e) for e in vp.evidence if e.text]
            if parts:
                lines.append(f"- **证据**：{'；'.join(parts)}。")
        if vp.expert_note:
            lines.append(f"- **专家补充**：{vp.expert_note}")
        return "\n".join(lines)

    @classmethod
    def _viewpoints_by_dimension(cls, cluster: ClusterArgumentReview) -> Dict[str, List[Viewpoint]]:
        grouped: Dict[str, List[Viewpoint]] = {dim: [] for dim in DIMENSION_ORDER}
        legacy: List[Viewpoint] = []
        for vp in cluster.viewpoints:
            if vp.dimension in grouped:
                grouped[vp.dimension].append(vp)
            else:
                legacy.append(vp)
        if legacy and not any(grouped.values()):
            grouped["policy"] = legacy
        return grouped

    @classmethod
    def cluster_to_summary(cls, cluster: ClusterArgumentReview) -> str:
        """生成按四维组织的 markdown 摘要文本。"""
        if cluster.viewpoints:
            blocks: List[str] = []
            if cluster.theme:
                blocks.append(f"### **共同主题**\n{cluster.theme}")

            grouped = cls._viewpoints_by_dimension(cluster)
            has_dimension_structure = any(
                vp.dimension in DIMENSION_ORDER for vp in cluster.viewpoints
            )

            if has_dimension_structure:
                blocks.append("### **观点与材料整理**\n")
                for dimension in DIMENSION_ORDER:
                    items = grouped.get(dimension, [])
                    if not items:
                        continue
                    blocks.append(f"### **{DIMENSION_TITLES[dimension]}**")
                    for i, vp in enumerate(items, 1):
                        blocks.append(cls.viewpoint_to_markdown(vp, i, label="要点"))
            else:
                blocks.append("### **主要论点和观点**\n")
                for i, vp in enumerate(cluster.viewpoints, 1):
                    blocks.append(cls.viewpoint_to_markdown(vp, i, label="论点"))

            if cluster.expert_cluster_note:
                blocks.append(f"### **专家聚类意见**\n{cluster.expert_cluster_note}")
            return "\n\n".join(blocks)

        return cluster.raw_summary or "（暂无论点总结）"

    @classmethod
    def cluster_to_evidence_text(cls, cluster: ClusterArgumentReview) -> str:
        """生成供报告写作使用的结构化证据摘要。"""
        lines: List[str] = []
        if cluster.theme:
            lines.append(f"共同主题: {cluster.theme}")

        grouped = cls._viewpoints_by_dimension(cluster)
        has_dimension_structure = any(
            vp.dimension in DIMENSION_ORDER for vp in cluster.viewpoints
        )

        if has_dimension_structure:
            for dimension in DIMENSION_ORDER:
                items = grouped.get(dimension, [])
                if not items:
                    continue
                lines.append(f"\n【{DIMENSION_TITLES[dimension]}】")
                for i, vp in enumerate(items, 1):
                    lines.append(f"  要点{i}: {vp.title}")
                    if vp.explanation:
                        lines.append(f"    解释: {vp.explanation}")
                    for e in vp.evidence:
                        if e.text:
                            lines.append(f"    证据: {cls.format_evidence_line(e)}")
        else:
            for i, vp in enumerate(cluster.viewpoints, 1):
                lines.append(f"\n论点{i}: {vp.title}")
                if vp.explanation:
                    lines.append(f"  解释: {vp.explanation}")
                for e in vp.evidence:
                    if e.text:
                        lines.append(f"  证据: {cls.format_evidence_line(e)}")

        return "\n".join(lines)

    @classmethod
    def to_report_clusters(cls, session: ReviewSession, max_tweets: int = 5) -> List[Dict[str, Any]]:
        """
        转为 generate_report / PlanWriteAgent 使用的 clusters 结构。
        """
        result: List[Dict[str, Any]] = []
        for cluster in session.clusters:
            tweets = cluster.cluster_tweets[:max_tweets]
            if not tweets:
                tweets = cluster.representative_tweets[:max_tweets]

            tweet_payload = [
                {
                    "id": t.get("id", ""),
                    "content_id": t.get("content_id", t.get("id", "")),
                    "text": t.get("text", ""),
                    "title": t.get("title", ""),
                    "author_name": t.get("author_name", ""),
                    "publish_time": t.get("publish_time", ""),
                    "platform": t.get("platform", ""),
                    "like_count": t.get("like_count", 0),
                    "share_count": t.get("share_count", 0),
                    "total_comment_count": t.get("total_comment_count", 0),
                }
                for t in tweets
            ]

            grouped = cls._viewpoints_by_dimension(cluster)
            dimensions_payload = {
                dim: [vp.to_dict() for vp in grouped.get(dim, [])]
                for dim in DIMENSION_ORDER
            }

            result.append(
                {
                    "id": cluster.cluster_id,
                    "theme": cluster.theme,
                    "summary": cls.cluster_to_summary(cluster),
                    "structured_summary": cls.cluster_to_evidence_text(cluster),
                    "viewpoints": [v.to_dict() for v in cluster.viewpoints],
                    "dimensions": dimensions_payload,
                    "expert_cluster_note": cluster.expert_cluster_note,
                    "review_status": cluster.status,
                    "tweets": tweet_payload,
                }
            )
        return result
