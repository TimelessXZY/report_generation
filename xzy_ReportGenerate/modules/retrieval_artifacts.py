#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检索产物落盘。

设计原则：
- 报告/论点生成仍以 paragraph 为主要依据；
- 检索阶段并行检索 Top 文章（仅使用用户原始 query）；
- 观点生成阶段再将文章落盘到 review_arguements/{timestamp}_{query}/ 。
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from modules.vector_search import search_vectors

DEFAULT_ARTICLE_INDEX = "zaobao_articles"
DEFAULT_REVIEW_BASE = Path(__file__).resolve().parent.parent / "review_arguements"
DEFAULT_TOP_ARTICLES = 10
DEFAULT_PARAGRAPHS_PER_CLUSTER = 5


def _safe_query(query: str) -> str:
    safe = re.sub(r"[^\w\s-]", "", query or "").strip()[:40]
    return re.sub(r"[\s]+", "_", safe) or "query"


def build_review_artifacts_dir(
    query: str,
    timestamp: Optional[str] = None,
    base_dir: Optional[Path] = None,
) -> Path:
    """
    生成本次运行的证据子目录：review_arguements/{timestamp}_{query}/

    时间戳与具体用户 query 共同决定目录名，便于按任务归档。
    """
    base_dir = Path(base_dir or DEFAULT_REVIEW_BASE)
    base_dir.mkdir(parents=True, exist_ok=True)

    ts = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    folder_name = f"{ts}_{_safe_query(query)}"
    out_dir = base_dir / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def search_articles(
    clustering_tool: Any,
    query: str,
    size: int = DEFAULT_TOP_ARTICLES,
    index_name: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """在文章索引上按 title_vector 做语义检索（辅助参考，不参与聚类）。"""
    index_name = index_name or getattr(clustering_tool, "article_index", DEFAULT_ARTICLE_INDEX)
    clustering_tool.load_model()

    query_vector = clustering_tool.model.encode(query).tolist()

    print(f"[辅助检索] 相关文章，索引={index_name}，用户 query='{query}'，数量={size}")
    try:
        response = search_vectors(clustering_tool.es, index_name, "title_vector", query_vector, size,
                                  ["id", "title", "author", "publish_date", "url", "url_cls", "paragraph_ids"])
    except Exception as e:
        print(f"文章检索出错: {e}")
        return []

    results: List[Dict[str, Any]] = []
    for hit in response["hits"]["hits"]:
        source = hit["_source"]
        results.append({
            "score": hit["_score"],
            "id": str(source.get("id", hit["_id"])),
            "title": (source.get("title") or "").strip(),
            "author": source.get("author"),
            "publish_date": source.get("publish_date"),
            "url": source.get("url"),
            "url_cls": source.get("url_cls"),
            "paragraph_ids": source.get("paragraph_ids") or [],
        })

    print(f"[辅助检索] 找到 {len(results)} 篇相关文章（仅落盘备查，报告仍以段落为主）")
    return results


def retrieve_top_articles(
    clustering_tool: Any,
    query: str,
    top_articles: int = DEFAULT_TOP_ARTICLES,
    article_index: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """检索阶段：仅基于用户原始 query 检索 Top 文章。"""
    return search_articles(
        clustering_tool,
        query=query,
        size=top_articles,
        index_name=article_index,
    )


def collect_argument_evidence_refs(
    cluster_results: Dict[str, Any],
    max_paragraphs_per_cluster: int = DEFAULT_PARAGRAPHS_PER_CLUSTER,
) -> Tuple[Set[str], Dict[str, Dict[str, Any]]]:
    """
    收集观点 markdown 中展示的段落及其 article_id。

    Returns:
        (article_id 集合, article_id -> {clusters, paragraph_ids})
    """
    article_ids: Set[str] = set()
    refs: Dict[str, Dict[str, Any]] = {}

    cluster_ids = cluster_results.get("representative_samples", {}).keys()
    for cluster_id in cluster_ids:
        paragraphs = get_cluster_paragraphs_for_markdown(
            cluster_results,
            cluster_id,
            max_items=max_paragraphs_per_cluster,
        )
        for para in paragraphs:
            aid = para.get("article_id")
            if aid is None:
                continue
            aid_str = str(aid)
            article_ids.add(aid_str)
            entry = refs.setdefault(
                aid_str,
                {"clusters": [], "paragraph_ids": []},
            )
            if cluster_id not in entry["clusters"]:
                entry["clusters"].append(cluster_id)
            pid = str(para.get("content_id") or para.get("id") or "")
            if pid and pid not in entry["paragraph_ids"]:
                entry["paragraph_ids"].append(pid)

    return article_ids, refs


def fetch_articles_by_ids(
    clustering_tool: Any,
    article_ids: Set[str],
    index_name: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """按 id 从文章索引批量获取文章元数据。"""
    if not article_ids:
        return []

    index_name = index_name or getattr(clustering_tool, "article_index", DEFAULT_ARTICLE_INDEX)
    ids = sorted(article_ids, key=lambda x: (len(x), x))

    try:
        response = clustering_tool.es.mget(
            index=index_name,
            body={"ids": ids},
        )
    except TypeError:
        response = clustering_tool.es.mget(
            body={
                "docs": [{"_index": index_name, "_id": aid} for aid in ids],
            }
        )
    except Exception as e:
        print(f"按 ID 获取文章失败: {e}")
        return []

    docs = response.get("docs", [])
    results: List[Dict[str, Any]] = []
    for doc in docs:
        if not doc.get("found"):
            continue
        source = doc.get("_source", {})
        results.append({
            "id": str(source.get("id", doc.get("_id"))),
            "title": (source.get("title") or "").strip(),
            "author": source.get("author"),
            "publish_date": source.get("publish_date"),
            "url": source.get("url"),
            "url_cls": source.get("url_cls"),
            "paragraph_ids": source.get("paragraph_ids") or [],
        })
    print(f"[观点证据] 按段落 article_id 获取到 {len(results)} 篇文章")
    return results


def build_combined_articles_export(
    retrieved_articles: List[Dict[str, Any]],
    paragraph_articles: List[Dict[str, Any]],
    paragraph_refs: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """合并「查询检索文章」与「观点段落对应文章」，并标注来源。"""
    combined: Dict[str, Dict[str, Any]] = {}

    for article in retrieved_articles:
        aid = str(article.get("id", ""))
        if not aid:
            continue
        refs = paragraph_refs.get(aid, {})
        combined[aid] = {
            **article,
            "source": "query_retrieval",
            "referenced_clusters": refs.get("clusters", []),
            "referenced_paragraph_ids": refs.get("paragraph_ids", []),
        }

    for article in paragraph_articles:
        aid = str(article.get("id", ""))
        if not aid:
            continue
        refs = paragraph_refs.get(aid, {})
        if aid in combined:
            combined[aid]["source"] = "both"
            combined[aid]["referenced_clusters"] = refs.get("clusters", [])
            combined[aid]["referenced_paragraph_ids"] = refs.get("paragraph_ids", [])
        else:
            combined[aid] = {
                **article,
                "score": None,
                "source": "argument_paragraph",
                "referenced_clusters": refs.get("clusters", []),
                "referenced_paragraph_ids": refs.get("paragraph_ids", []),
            }

    source_order = {"argument_paragraph": 0, "both": 1, "query_retrieval": 2}
    return sorted(
        combined.values(),
        key=lambda item: (
            source_order.get(item.get("source", ""), 9),
            -(item.get("score") or 0),
            item.get("id", ""),
        ),
    )


def get_cluster_paragraphs_for_markdown(
    cluster_results: Dict[str, Any],
    cluster_id: str,
    max_items: int = DEFAULT_PARAGRAPHS_PER_CLUSTER,
) -> List[Dict[str, Any]]:
    """为观点 markdown 选取聚类相关段落（报告主证据来源）。"""
    clusters = cluster_results.get("clusters", {})
    representatives = cluster_results.get("representative_samples", {}).get(cluster_id, [])
    all_items = clusters.get(cluster_id, [])

    selected: List[Dict[str, Any]] = []
    seen = set()

    for item in representatives:
        key = str(item.get("content_id") or item.get("id"))
        if key in seen:
            continue
        seen.add(key)
        selected.append(item)
        if len(selected) >= max_items:
            return selected

    remaining = sorted(all_items, key=lambda x: x.get("score", 0), reverse=True)
    for item in remaining:
        key = str(item.get("content_id") or item.get("id"))
        if key in seen:
            continue
        seen.add(key)
        selected.append(item)
        if len(selected) >= max_items:
            break
    return selected


def format_paragraph_markdown(paragraphs: List[Dict[str, Any]]) -> List[str]:
    lines: List[str] = []
    if not paragraphs:
        lines.append("_（无相关段落）_")
        return lines

    for idx, para in enumerate(paragraphs, 1):
        lines.append(f"**段落 {idx}**")
        if para.get("article_id") is not None:
            lines.append(f"- 文章ID: {para['article_id']}")
        if para.get("id") or para.get("content_id"):
            lines.append(f"- 段落ID: {para.get('content_id', para.get('id'))}")
        if para.get("score") is not None:
            lines.append(f"- 相关度分数: {para['score']:.4f}")
        lines.append(f"- 内容: {para.get('text', '')}")
        lines.append("")
    return lines


def _format_single_article_block(article: Dict[str, Any], idx: int) -> List[str]:
    source_map = {
        "argument_paragraph": "观点段落证据",
        "query_retrieval": "查询语义检索",
        "both": "观点段落证据 + 查询语义检索",
    }
    lines = [
        f"## 文章 {idx}",
        f"- ID: {article.get('id')}",
        f"- 来源: {source_map.get(article.get('source', ''), article.get('source', ''))}",
    ]
    if article.get("score") is not None:
        lines.append(f"- 相关度分数: {article['score']:.4f}")
    if article.get("referenced_clusters"):
        lines.append(f"- 关联聚类: {', '.join(article['referenced_clusters'])}")
    if article.get("referenced_paragraph_ids"):
        lines.append(f"- 关联段落ID: {', '.join(article['referenced_paragraph_ids'])}")
    lines.append(f"- 标题: {article.get('title', '')}")
    if article.get("publish_date"):
        lines.append(f"- 发布日期: {article['publish_date']}")
    if article.get("url_cls"):
        lines.append(f"- 栏目: {article['url_cls']}")
    if article.get("url"):
        lines.append(f"- 链接: {article['url']}")
    lines.append("")
    return lines


def format_article_markdown(articles: List[Dict[str, Any]], query: str) -> str:
    evidence_articles = [
        a for a in articles if a.get("source") in {"argument_paragraph", "both"}
    ]
    retrieval_articles = [
        a for a in articles if a.get("source") == "query_retrieval"
    ]

    lines = [
        "# 相关文章汇总",
        "",
        f"- 用户查询: {query}",
        f"- 文章总数: {len(articles)}",
        f"- 观点段落对应文章: {len(evidence_articles)}",
        f"- 仅查询检索文章: {len(retrieval_articles)}",
        f"- 说明: 报告论点主要依据 paragraph 检索与聚类；文章列表同时包含观点所用段落所属文章。",
        f"- 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]

    lines.append("## 一、观点所用段落对应的文章")
    lines.append("")
    if evidence_articles:
        for idx, article in enumerate(evidence_articles, 1):
            lines.extend(_format_single_article_block(article, idx))
    else:
        lines.append("_（无）_")
        lines.append("")

    lines.append("## 二、查询语义检索 Top 文章（辅助参考）")
    lines.append("")
    if retrieval_articles:
        for idx, article in enumerate(retrieval_articles, 1):
            lines.extend(_format_single_article_block(article, idx))
    else:
        lines.append("_（无额外检索文章，相关文章均来自观点段落）_")
        lines.append("")

    return "\n".join(lines)


def save_articles_at_argument_phase(
    retrieved_articles: List[Dict[str, Any]],
    query: str,
    artifacts_dir: Path,
    report_style: str = "shelun",
    cluster_results: Optional[Dict[str, Any]] = None,
    clustering_tool: Optional[Any] = None,
    article_index: Optional[str] = None,
) -> Path:
    """
    观点生成阶段：落盘查询检索文章 + 观点所用段落对应文章。

    目录结构：
      review_arguements/{timestamp}_{query}/
        meta.json
        articles.jsonl
        articles.md
    """
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    paragraph_refs: Dict[str, Dict[str, Any]] = {}
    paragraph_articles: List[Dict[str, Any]] = []

    if cluster_results and clustering_tool is not None:
        evidence_article_ids, paragraph_refs = collect_argument_evidence_refs(cluster_results)
        paragraph_articles = fetch_articles_by_ids(
            clustering_tool,
            evidence_article_ids,
            index_name=article_index,
        )

    articles = build_combined_articles_export(
        retrieved_articles,
        paragraph_articles,
        paragraph_refs,
    )

    evidence_count = sum(1 for a in articles if a.get("source") in {"argument_paragraph", "both"})
    retrieval_only_count = sum(1 for a in articles if a.get("source") == "query_retrieval")

    meta = {
        "query": query,
        "report_style": report_style,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "article_count": len(articles),
        "argument_paragraph_article_count": evidence_count,
        "query_retrieval_only_count": retrieval_only_count,
        "argument_paragraph_ids": sorted(paragraph_refs.keys()),
        "primary_evidence": "paragraph",
        "note": "articles.jsonl 含查询检索文章与观点 markdown 所用段落对应文章。",
    }
    (artifacts_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with (artifacts_dir / "articles.jsonl").open("w", encoding="utf-8") as f:
        for item in articles:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    (artifacts_dir / "articles.md").write_text(
        format_article_markdown(articles, query=query),
        encoding="utf-8",
    )
    print(
        f"观点生成阶段：文章已落盘到 {artifacts_dir} "
        f"(共 {len(articles)} 篇，其中观点段落对应 {evidence_count} 篇)"
    )
    return {
        "artifacts_dir": artifacts_dir,
        "article_count": len(articles),
        "argument_paragraph_article_count": evidence_count,
        "query_retrieval_only_count": retrieval_only_count,
        "articles": articles,
    }
