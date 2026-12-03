#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""论点审阅数据结构。"""

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from .sanitize import sanitize_tweets

# 观点四维组织：政策/措施 → 成果 → 问题挑战 → 未来机遇
DIMENSION_ORDER = ["policy", "achievement", "challenge", "opportunity"]

DIMENSION_TITLES: Dict[str, str] = {
    "policy": "一、相关主题的政策和战略、措施",
    "achievement": "二、措施之下取得的成果",
    "challenge": "三、面临的问题和挑战",
    "opportunity": "四、未来面临的机遇",
}


@dataclass
class EvidenceItem:
    """单条证据，关联代表 tweet 编号。"""

    text: str
    tweet_ref: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvidenceItem":
        return cls(
            text=str(data.get("text", "")),
            tweet_ref=data.get("tweet_ref"),
        )


@dataclass
class Viewpoint:
    """单个论点（含解释、证据、专家补充、所属维度）。"""

    id: str
    title: str
    explanation: str = ""
    evidence: List[EvidenceItem] = field(default_factory=list)
    expert_note: str = ""
    source: str = "llm"  # llm | expert
    dimension: str = "policy"  # policy | achievement | challenge | opportunity | general

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["evidence"] = [e.to_dict() if isinstance(e, EvidenceItem) else e for e in self.evidence]
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Viewpoint":
        evidence_raw = data.get("evidence", [])
        evidence = [
            EvidenceItem.from_dict(e) if isinstance(e, dict) else EvidenceItem(text=str(e))
            for e in evidence_raw
        ]
        return cls(
            id=str(data.get("id", "")),
            title=str(data.get("title", "")),
            explanation=str(data.get("explanation", "")),
            evidence=evidence,
            expert_note=str(data.get("expert_note", "")),
            source=str(data.get("source", "llm")),
            dimension=str(data.get("dimension", "policy")),
        )


@dataclass
class ClusterArgumentReview:
    """单个聚类的论点审阅包。"""

    cluster_id: str
    theme: str = ""
    viewpoints: List[Viewpoint] = field(default_factory=list)
    raw_summary: str = ""
    representative_tweets: List[Dict[str, Any]] = field(default_factory=list)
    cluster_tweets: List[Dict[str, Any]] = field(default_factory=list)
    expert_cluster_note: str = ""
    status: str = "draft"  # draft | approved

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "theme": self.theme,
            "viewpoints": [v.to_dict() for v in self.viewpoints],
            "raw_summary": self.raw_summary,
            "representative_tweets": sanitize_tweets(self.representative_tweets),
            "cluster_tweets": sanitize_tweets(self.cluster_tweets),
            "expert_cluster_note": self.expert_cluster_note,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ClusterArgumentReview":
        viewpoints = [Viewpoint.from_dict(v) for v in data.get("viewpoints", [])]
        return cls(
            cluster_id=str(data.get("cluster_id", "")),
            theme=str(data.get("theme", "")),
            viewpoints=viewpoints,
            raw_summary=str(data.get("raw_summary", "")),
            representative_tweets=list(data.get("representative_tweets", [])),
            cluster_tweets=list(data.get("cluster_tweets", [])),
            expert_cluster_note=str(data.get("expert_cluster_note", "")),
            status=str(data.get("status", "draft")),
        )


@dataclass
class ReviewSession:
    """完整审阅会话（可持久化、可恢复后续报告生成）。"""

    query: str
    report_style: str
    clusters: List[ClusterArgumentReview] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    updated_at: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    expert_name: str = ""
    approved: bool = False
    stats: Dict[str, Any] = field(default_factory=dict)

    def touch(self) -> None:
        self.updated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "report_style": self.report_style,
            "clusters": [c.to_dict() for c in self.clusters],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "expert_name": self.expert_name,
            "approved": self.approved,
            "stats": self.stats,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ReviewSession":
        clusters = [ClusterArgumentReview.from_dict(c) for c in data.get("clusters", [])]
        return cls(
            query=str(data.get("query", "")),
            report_style=str(data.get("report_style", "shelun")),
            clusters=clusters,
            created_at=str(data.get("created_at", "")),
            updated_at=str(data.get("updated_at", "")),
            expert_name=str(data.get("expert_name", "")),
            approved=bool(data.get("approved", False)),
            stats=dict(data.get("stats", {})),
        )
