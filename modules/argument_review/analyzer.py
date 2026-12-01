#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
论点分析器：基于聚类代表样本调用 LLM，解析为结构化论点与证据。
"""

import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from .models import (
    DIMENSION_ORDER,
    DIMENSION_TITLES,
    ClusterArgumentReview,
    EvidenceItem,
    ReviewSession,
    Viewpoint,
)
from .sanitize import sanitize_tweets


class ArgumentSummaryParser:
    """解析 LLM 返回的论点总结文本为结构化对象。"""

    THEME_PATTERNS = [
        re.compile(r"###\s*\*?\*?共同主题\*?\*?\s*\n(.+?)(?=\n###|\n####|\Z)", re.DOTALL),
        re.compile(r"共同主题[：:]\s*(.+?)(?=\n###|\n####|\n\d+\.|\Z)", re.DOTALL),
    ]

    # 新格式：要点；兼容旧格式：论点
    POINT_PATTERN = re.compile(
        r"####\s*\*?\*?(?:要点|论点)\s*(\d+)\s*[：:]\s*(.+?)\*?\*?\s*\n(.*?)(?=\n####\s*\*?\*?(?:要点|论点)|\Z)",
        re.DOTALL,
    )

    # 兼容旧版「主要论点和观点」区块
    LEGACY_VIEWPOINT_PATTERN = re.compile(
        r"####\s*\*?\*?论点\s*(\d+)\s*[：:]\s*(.+?)\*?\*?\s*\n(.*?)(?=\n####\s*\*?\*?论点|\Z)",
        re.DOTALL,
    )

    EXPLANATION_PATTERN = re.compile(r"-\s*\*?\*?解释\*?\*?[：:]\s*(.+?)(?=\n-\s*\*?\*?|\Z)", re.DOTALL)
    EVIDENCE_PATTERN = re.compile(r"-\s*\*?\*?证据\*?\*?[：:]\s*(.+?)(?=\n-\s*\*?\*?|\Z)", re.DOTALL)
    EVIDENCE_REF_PATTERN = re.compile(
        r"[（(]\s*(?:段落|tweet)\s*(\d+)\s*[）)]",
        re.IGNORECASE,
    )

    DIMENSION_SECTION_PATTERNS: Dict[str, List[re.Pattern]] = {
        "policy": [
            re.compile(
                r"###\s*\*?\*?一[、.]?\s*相关主题的政策和战略[、,]?\s*措施\*?\*?\s*\n(.*?)(?=\n###\s*\*?\*?二|\Z)",
                re.DOTALL,
            ),
        ],
        "achievement": [
            re.compile(
                r"###\s*\*?\*?二[、.]?\s*措施之下取得的成果\*?\*?\s*\n(.*?)(?=\n###\s*\*?\*?三|\Z)",
                re.DOTALL,
            ),
        ],
        "challenge": [
            re.compile(
                r"###\s*\*?\*?三[、.]?\s*面临的问题和挑战\*?\*?\s*\n(.*?)(?=\n###\s*\*?\*?四|\Z)",
                re.DOTALL,
            ),
        ],
        "opportunity": [
            re.compile(
                r"###\s*\*?\*?四[、.]?\s*未来面临的机遇\*?\*?\s*\n(.*?)(?=\n###\s*\*?\*?|\Z)",
                re.DOTALL,
            ),
        ],
    }

    @classmethod
    def parse_theme(cls, text: str) -> str:
        for pat in cls.THEME_PATTERNS:
            m = pat.search(text)
            if m:
                return m.group(1).strip().strip("*").strip()
        return ""

    @classmethod
    def _split_evidence_parts(cls, evidence_text: str) -> List[EvidenceItem]:
        """将证据行拆分为多条，并提取段落编号引用。"""
        evidence_text = evidence_text.strip().rstrip("。")
        if not evidence_text:
            return []

        chunks = re.split(r"[；;]\s*", evidence_text)
        items: List[EvidenceItem] = []
        for chunk in chunks:
            chunk = chunk.strip()
            if not chunk:
                continue
            refs = cls.EVIDENCE_REF_PATTERN.findall(chunk)
            tweet_ref = int(refs[-1]) if refs else None
            clean = cls.EVIDENCE_REF_PATTERN.sub("", chunk).strip()
            if clean:
                items.append(EvidenceItem(text=clean, tweet_ref=tweet_ref))
        return items

    @classmethod
    def _parse_points_from_block(
        cls,
        block: str,
        dimension: str,
        id_prefix: str,
    ) -> List[Viewpoint]:
        viewpoints: List[Viewpoint] = []
        for m in cls.POINT_PATTERN.finditer(block):
            idx = m.group(1)
            title = m.group(2).strip().strip("*").strip()
            body = m.group(3)

            explanation = ""
            em = cls.EXPLANATION_PATTERN.search(body)
            if em:
                explanation = em.group(1).strip()

            evidence: List[EvidenceItem] = []
            evm = cls.EVIDENCE_PATTERN.search(body)
            if evm:
                evidence = cls._split_evidence_parts(evm.group(1))

            viewpoints.append(
                Viewpoint(
                    id=f"{id_prefix}_{idx}",
                    title=title,
                    explanation=explanation,
                    evidence=evidence,
                    source="llm",
                    dimension=dimension,
                )
            )
        return viewpoints

    @classmethod
    def parse_viewpoints_by_dimension(cls, text: str) -> List[Viewpoint]:
        """按四维结构解析要点。"""
        all_viewpoints: List[Viewpoint] = []
        for dimension in DIMENSION_ORDER:
            section_body = ""
            for pat in cls.DIMENSION_SECTION_PATTERNS.get(dimension, []):
                m = pat.search(text)
                if m:
                    section_body = m.group(1).strip()
                    break
            if section_body:
                all_viewpoints.extend(
                    cls._parse_points_from_block(section_body, dimension, dimension)
                )
        return all_viewpoints

    @classmethod
    def parse_viewpoints_legacy(cls, text: str) -> List[Viewpoint]:
        """解析旧版「论点N」格式，归入 general 维度。"""
        viewpoints: List[Viewpoint] = []
        for m in cls.LEGACY_VIEWPOINT_PATTERN.finditer(text):
            idx = m.group(1)
            title = m.group(2).strip().strip("*").strip()
            body = m.group(3)

            explanation = ""
            em = cls.EXPLANATION_PATTERN.search(body)
            if em:
                explanation = em.group(1).strip()

            evidence: List[EvidenceItem] = []
            evm = cls.EVIDENCE_PATTERN.search(body)
            if evm:
                evidence = cls._split_evidence_parts(evm.group(1))

            viewpoints.append(
                Viewpoint(
                    id=f"vp_{idx}",
                    title=title,
                    explanation=explanation,
                    evidence=evidence,
                    source="llm",
                    dimension="general",
                )
            )
        return viewpoints

    @classmethod
    def parse(cls, raw_summary: str) -> Tuple[str, List[Viewpoint]]:
        theme = cls.parse_theme(raw_summary)
        viewpoints = cls.parse_viewpoints_by_dimension(raw_summary)
        if not viewpoints:
            viewpoints = cls.parse_viewpoints_legacy(raw_summary)
        return theme, viewpoints


class ArgumentAnalyzer:
    """
    为每个聚类生成论点总结，并构建可进入专家审阅的 ReviewSession。
    """

    def __init__(
        self,
        llm: Any,
        load_prompt_func: Callable[[str], str],
        temperature: float = 0.3,
    ) -> None:
        self.llm = llm
        self.load_prompt = load_prompt_func
        self.temperature = temperature
        self.parser = ArgumentSummaryParser()

    def _build_paragraphs_text(self, samples: List[Dict[str, Any]]) -> str:
        lines = []
        for i, sample in enumerate(samples):
            lines.append(f"段落{i + 1}：{sample.get('text', '')}\n")
        return "\n".join(lines)

    def _summarize_cluster(
        self,
        cluster_id: str,
        samples: List[Dict[str, Any]],
        prompt_template: str,
    ) -> str:
        paragraphs_text = self._build_paragraphs_text(samples)
        prompt = prompt_template.format(paragraphs=paragraphs_text)
        print(f"生成聚类 {cluster_id} 的论点总结...")
        try:
            summary = self.llm.chat(prompt, temperature=self.temperature)
            print(f"聚类 {cluster_id} 的论点总结生成完成")
            return summary or ""
        except Exception as e:
            print(f"生成聚类 {cluster_id} 总结时出错: {e}")
            return f"生成总结失败: {str(e)}"

    def analyze_cluster(
        self,
        cluster_id: str,
        representative_samples: List[Dict[str, Any]],
        cluster_tweets: List[Dict[str, Any]],
        prompt_template: Optional[str] = None,
    ) -> ClusterArgumentReview:
        if not prompt_template:
            prompt_template = self.load_prompt("argument_summary_prompt")

        raw_summary = self._summarize_cluster(cluster_id, representative_samples, prompt_template)
        theme, viewpoints = self.parser.parse(raw_summary)

        return ClusterArgumentReview(
            cluster_id=cluster_id,
            theme=theme,
            viewpoints=viewpoints,
            raw_summary=raw_summary,
            representative_tweets=sanitize_tweets(representative_samples),
            cluster_tweets=sanitize_tweets(cluster_tweets),
            status="draft",
        )

    def build_review_session(
        self,
        query: str,
        report_style: str,
        cluster_results: Dict[str, Any],
        prompt_template: Optional[str] = None,
        stats: Optional[Dict[str, Any]] = None,
    ) -> ReviewSession:
        """
        分析所有聚类并返回完整审阅会话。
        """
        representative_samples = cluster_results.get("representative_samples", {})
        all_clusters = cluster_results.get("clusters", {})

        reviews: List[ClusterArgumentReview] = []
        for cluster_id, samples in representative_samples.items():
            cluster_tweets = all_clusters.get(cluster_id, [])
            review = self.analyze_cluster(
                cluster_id=cluster_id,
                representative_samples=samples,
                cluster_tweets=cluster_tweets,
                prompt_template=prompt_template,
            )
            reviews.append(review)

        return ReviewSession(
            query=query,
            report_style=report_style,
            clusters=reviews,
            stats=stats or {},
        )

    def summaries_dict(self, session: ReviewSession) -> Dict[str, str]:
        """兼容旧接口：cluster_id -> summary 文本。"""
        from .formatter import ArgumentFormatter

        return {
            c.cluster_id: ArgumentFormatter.cluster_to_summary(c)
            for c in session.clusters
        }
