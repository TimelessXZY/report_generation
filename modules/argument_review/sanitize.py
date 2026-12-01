#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""审阅会话序列化前的数据清洗（去除向量等大字段）。"""

from typing import Any, Dict, List, Set

# 持久化时剔除的字段（聚类阶段附带，审阅/报告不需要）
EMBEDDING_KEYS: Set[str] = frozenset({"embedding", "text_vector"})


def strip_embedding_fields(data: Any) -> Any:
    """
    递归移除 dict/list 中的 embedding 类字段。
    用于保存 review_sessions JSON 前瘦身。
    """
    if isinstance(data, dict):
        return {
            key: strip_embedding_fields(value)
            for key, value in data.items()
            if key not in EMBEDDING_KEYS
        }
    if isinstance(data, list):
        return [strip_embedding_fields(item) for item in data]
    return data


def sanitize_tweets(tweets: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """清洗 tweet 列表，去掉 embedding。"""
    if not tweets:
        return []
    cleaned = strip_embedding_fields(tweets)
    return cleaned if isinstance(cleaned, list) else []


def sanitize_session_dict(data: Dict[str, Any]) -> Dict[str, Any]:
    """清洗完整审阅会话字典，供 JSON 写入。"""
    cleaned = strip_embedding_fields(data)
    return cleaned if isinstance(cleaned, dict) else data
