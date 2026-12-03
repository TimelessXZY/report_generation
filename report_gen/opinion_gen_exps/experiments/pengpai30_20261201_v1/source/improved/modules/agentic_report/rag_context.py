"""
Agentic RAG：按角色动态补充检索上下文。

v2 第一版：所有角色共享相同的聚类段落上下文。
后续版本可以接入 ES，为不同角色做二次检索（如安全专家优先检索地缘/军事相关段落）。
"""

from typing import Any, Dict, List


def build_role_context(
    query: str,
    clusters: Dict[str, List[Dict[str, Any]]],
    retrieved_articles: List[Dict[str, Any]],
    roles: List[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    """
    为每个角色构建上下文段落列表。

    参数
    ----
    query : 用户检索问题
    clusters : {cluster_id: [paragraph_dict, ...]}
    retrieved_articles : 辅助检索的文章列表
    roles : 角色定义列表

    返回
    ----
    {role_id: [paragraph_dict, ...]}  目前所有角色使用相同段落。
    """
    all_paragraphs: List[Dict[str, Any]] = []
    for paras in clusters.values():
        all_paragraphs.extend(paras)

    # 去重（按 content_id / id）
    seen: set = set()
    deduped: List[Dict[str, Any]] = []
    for p in all_paragraphs:
        pid = p.get("content_id") or p.get("id", "")
        if pid not in seen:
            seen.add(pid)
            deduped.append(p)

    return {role["id"]: deduped for role in roles}
