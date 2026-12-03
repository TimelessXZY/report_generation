from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# ── v1 数据结构（保留，供旧调用路径兼容） ──────────────────────────────────

@dataclass
class AgentClaim:
    id: str
    cluster_id: str
    role: str
    title: str
    explanation: str
    evidence_ids: List[str] = field(default_factory=list)
    confidence: float = 0.5


@dataclass
class AgenticClusterResult:
    cluster_id: str
    summary: str
    claims: List["AgentClaim"]
    challenges: List[str]
    verdicts: List["FactVerdict"]
    paragraphs: List[Dict[str, Any]]


# ── v2 数据结构 ────────────────────────────────────────────────────────────

@dataclass
class EvidenceRef:
    """指向检索段落的引用，携带实际文本。"""
    paragraph_id: str
    article_id: Optional[str]
    text: str
    score: float = 0.0


@dataclass
class Claim:
    """v2 观点，携带完整证据引用。"""
    id: str
    cluster_id: str
    role: str
    title: str
    explanation: str
    evidence_refs: List[EvidenceRef] = field(default_factory=list)
    stance: str = "neutral"
    confidence: float = 0.5


@dataclass
class FactVerdict:
    """事实裁判对某一观点的判决（支持双裁判零和扩展字段）。"""
    claim_id: str
    supported: bool
    score: float
    issues: List[str] = field(default_factory=list)
    revised_text: Optional[str] = None   # 更稳妥的修订表述
    # 双裁判零和扩展（旧调用可不填）
    band: Optional[str] = None           # pass | conditional | reject
    judge_a_support: Optional[float] = None  # 0–10
    judge_b_support: Optional[float] = None  # 0–10
    judge_details: Optional[Dict[str, Any]] = None


@dataclass
class DebateMove:
    """博弈过程中的一步动作。"""
    round_id: int
    role: str
    action: str            # propose | challenge | revise | concede
    content: str
    target_claim_id: Optional[str] = None


@dataclass
class GameResult:
    """
    多角色博弈完整结果。
    final_clusters 格式与 PlanWriteAgent 消费格式对齐：
    [{"id": cluster_id, "summary": str, "tweets": [...paragraphs]}]
    """
    claims: List[Claim]
    debate_moves: List[DebateMove]
    fact_verdicts: List[FactVerdict]
    final_clusters: List[Dict[str, Any]]
    editorial_plan: Dict[str, Any]

    def to_report_clusters(self) -> List[Dict[str, Any]]:
        """返回供 PlanWriteAgent 消费的 clusters 列表。"""
        return self.final_clusters

    def to_cluster_summaries(self) -> Dict[str, str]:
        """返回 {cluster_id: summary_str} 供 save_arguments_markdown 使用。"""
        return {c["id"]: c.get("summary", "") for c in self.final_clusters}

    def to_debug_dict(self) -> Dict[str, Any]:
        """序列化为可落盘的 JSON-safe 字典。"""
        def _claim_dict(c: Claim) -> Dict[str, Any]:
            return {
                "id": c.id,
                "cluster_id": c.cluster_id,
                "role": c.role,
                "title": c.title,
                "explanation": c.explanation,
                "evidence_refs": [
                    {"paragraph_id": e.paragraph_id, "article_id": e.article_id,
                     "text": e.text[:120], "score": e.score}
                    for e in c.evidence_refs
                ],
                "stance": c.stance,
                "confidence": c.confidence,
            }

        def _verdict_dict(v: FactVerdict) -> Dict[str, Any]:
            return {
                "claim_id": v.claim_id,
                "supported": v.supported,
                "score": v.score,
                "issues": v.issues,
                "revised_text": v.revised_text,
                "band": v.band,
                "judge_a_support": v.judge_a_support,
                "judge_b_support": v.judge_b_support,
                "judge_details": v.judge_details,
            }

        def _move_dict(m: DebateMove) -> Dict[str, Any]:
            return {
                "round_id": m.round_id,
                "role": m.role,
                "action": m.action,
                "content": m.content[:300],
                "target_claim_id": m.target_claim_id,
            }

        return {
            "claims": [_claim_dict(c) for c in self.claims],
            "debate_moves": [_move_dict(m) for m in self.debate_moves],
            "fact_verdicts": [_verdict_dict(v) for v in self.fact_verdicts],
            "final_clusters": [
                {"id": fc["id"], "summary": fc.get("summary", "")[:500]}
                for fc in self.final_clusters
            ],
            "editorial_plan": self.editorial_plan,
        }
