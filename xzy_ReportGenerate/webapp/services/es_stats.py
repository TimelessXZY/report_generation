#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Elasticsearch 索引统计服务。

仅用于读取段落索引、文章索引的文档数量，供主界面展示。
该模块不加载向量模型，因此即使报告生成相关依赖缺失也能正常返回统计。
"""

from typing import Any, Dict

from elasticsearch import Elasticsearch

from webapp import config

_es_client: Elasticsearch = None


def _get_client() -> Elasticsearch:
    """惰性创建并复用 ES 客户端。"""
    global _es_client
    if _es_client is None:
        _es_client = Elasticsearch(
            [f"http://{config.ES_HOST}:{config.ES_PORT}"],
            request_timeout=15,
            max_retries=2,
            retry_on_timeout=True,
            verify_certs=False,
            ssl_show_warn=False,
        )
    return _es_client


def _count_index(client: Elasticsearch, index_name: str) -> int:
    """返回索引文档数；索引不存在或异常返回 -1。"""
    try:
        if not client.indices.exists(index=index_name):
            return -1
        return int(client.count(index=index_name)["count"])
    except Exception:
        return -1


def get_index_stats() -> Dict[str, Any]:
    """
    获取系统 ES 索引统计信息。

    Returns:
        {
          "connected": bool,
          "es_endpoint": str,
          "article_index": str,
          "paragraph_index": str,
          "article_count": int,    # -1 表示索引不存在/不可用
          "paragraph_count": int,
          "error": str | None
        }
    """
    endpoint = f"http://{config.ES_HOST}:{config.ES_PORT}"
    result: Dict[str, Any] = {
        "connected": False,
        "es_endpoint": endpoint,
        "article_index": config.ARTICLE_INDEX,
        "paragraph_index": config.PARAGRAPH_INDEX,
        "article_count": -1,
        "paragraph_count": -1,
        "error": None,
    }

    try:
        client = _get_client()
        if not client.ping():
            result["error"] = f"无法连接到 Elasticsearch ({endpoint})"
            return result
        result["connected"] = True
        result["article_count"] = _count_index(client, config.ARTICLE_INDEX)
        result["paragraph_count"] = _count_index(client, config.PARAGRAPH_INDEX)
    except Exception as e:
        result["error"] = f"读取索引统计失败: {e}"

    return result
