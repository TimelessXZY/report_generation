#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
论点审阅工作流：生成 → 专家交互 → 转为报告 clusters。
"""

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .analyzer import ArgumentAnalyzer
from .formatter import ArgumentFormatter
from .markdown_review import (
    read_cluster_summaries_from_markdown,
    save_arguments_markdown,
    wait_for_markdown_confirmation,
)
from .models import ReviewSession
from .session_store import ReviewSessionStore


def run_argument_review_phase(
    llm: Any,
    load_prompt_func: Callable[[str], str],
    query: str,
    report_style: str,
    cluster_results: Dict[str, Any],
    interactive: bool = True,
    review_session_path: Optional[str] = None,
    stats: Optional[Dict[str, Any]] = None,
    arguments_markdown_path: Optional[Path] = None,
) -> Tuple[ReviewSession, List[Dict[str, Any]], Optional[Path]]:
    """
    执行论点生成与可选的专家审阅，返回审阅会话与下游 clusters。

    Args:
        llm: 大模型实例
        load_prompt_func: 加载 prompt 的函数
        query: 用户查询
        report_style: 报告风格 shelun/gongwen
        cluster_results: 聚类结果
        interactive: 是否进入交互式专家审阅
        review_session_path: 若提供则加载已有会话并跳过 LLM 生成
        stats: 统计信息写入会话

    Returns:
        (review_session, clusters_for_report, saved_session_path)
    """
    store = ReviewSessionStore()

    markdown_summaries: Dict[str, str] = {}

    if review_session_path:
        session = store.load(Path(review_session_path))
        print(f"已加载审阅会话: {review_session_path}")
        markdown_path = save_arguments_markdown(
            session,
            path=arguments_markdown_path,
            cluster_results=cluster_results,
        )
        print(f"已导出当前观点到 markdown: {markdown_path}")
        if interactive:
            wait_for_markdown_confirmation(markdown_path)
            markdown_summaries = read_cluster_summaries_from_markdown(markdown_path)
        session.stats["argument_markdown_path"] = str(markdown_path)
    else:
        analyzer = ArgumentAnalyzer(llm=llm, load_prompt_func=load_prompt_func)
        session = analyzer.build_review_session(
            query=query,
            report_style=report_style,
            cluster_results=cluster_results,
            stats=stats,
        )

        markdown_path = save_arguments_markdown(
            session,
            path=arguments_markdown_path,
            cluster_results=cluster_results,
        )
        print(f"聚类观点已写入 markdown: {markdown_path}")
        session.stats["argument_markdown_path"] = str(markdown_path)

        if interactive:
            wait_for_markdown_confirmation(markdown_path)
            markdown_summaries = read_cluster_summaries_from_markdown(markdown_path)
            session.approved = True
            session.touch()

        clusters = ArgumentFormatter.to_report_clusters(session)
        if markdown_summaries:
            for cluster in clusters:
                cid = cluster.get("id", "")
                if cid in markdown_summaries:
                    cluster["summary"] = markdown_summaries[cid]
        saved_path = store.save(session)
        return session, clusters, saved_path

    clusters = ArgumentFormatter.to_report_clusters(session)
    if markdown_summaries:
        for cluster in clusters:
            cid = cluster.get("id", "")
            if cid in markdown_summaries:
                cluster["summary"] = markdown_summaries[cid]
    saved_path = store.save(session)
    return session, clusters, saved_path
