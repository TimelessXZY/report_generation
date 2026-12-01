#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Query 重写模块：
- 接收用户 query + 报告类型
- 调用 llm 生成更适合检索的查询词列表
"""

import json
import re
from typing import Any, Dict, List, TypedDict


class ReportState(TypedDict):
    """重写后的检索状态。"""
    rewritten_queries: List[str]


def _extract_json_text(raw_text: str) -> str:
    """
    从模型返回中提取 JSON 文本，兼容 ```json ... ``` 包裹格式。
    """
    if not raw_text:
        return ""

    text = raw_text.strip()

    fenced_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced_match:
        return fenced_match.group(1).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start:end + 1].strip()

    return text


def _normalize_queries(query: str, rewritten_queries: Any) -> List[str]:
    """
    清洗并补齐检索词，确保返回非空列表且包含原 query。
    """
    cleaned: List[str] = []

    if isinstance(rewritten_queries, list):
        for item in rewritten_queries:
            if isinstance(item, str):
                q = item.strip()
                if q and q not in cleaned:
                    cleaned.append(q)

    # 保证原 query 始终在第一位
    query = query.strip()
    if query:
        if query in cleaned:
            cleaned.remove(query)
        cleaned.insert(0, query)

    # 模型异常时的兜底
    if len(cleaned) == 1:
        cleaned.extend(
            [
                f"{query} 相关问题",
                f"{query} 存在的主要问题",
                f"{query} 原因分析",
                f"{query} 影响与趋势",
                f"{query} 对策建议",
            ]
        )

    return cleaned


def rewrite_query(query: str, llm: Any, report_type: str = "shelun") -> ReportState:
    """
    基于用户 query 生成检索词列表。

    Args:
        query: 用户输入问题
        llm: 具备 chat(text, temperature=..., system_message=...) 方法的模型对象
        report_type: 报告风格，可选 "shelun" 或 "gongwen"

    Returns:
        ReportState: {"rewritten_queries": [...]}
    """
    normalized_type = (report_type or "shelun").strip().lower()
    if normalized_type not in {"shelun", "gongwen"}:
        normalized_type = "shelun"

    prompt = f"""
请基于用户 query 生成一组适合中文知识库检索的“改写查询词”，并仅返回 JSON：
{{
  "rewritten_queries": [
    "...",
    "..."
  ]
}}

要求：
1. 不要局限于固定模板，按主题自由扩展，覆盖不同检索角度。
2. 返回 5-12 条查询词，优先短句，避免冗长、避免重复。
3. 查询词应具备互补性，可覆盖：定义背景、现状趋势、核心争议、成因机制、影响评估、对策建议、典型案例等角度（按主题择优，不必全部包含）。
4. rewritten_queries 第一条必须是原 query（原文保留）。
5. report_type 为 shelun（社论）时，可加强时代背景、现实意义、价值导向、战略意义角度。
6. report_type 为 gongwen（公文）时，可加强问题识别、原因归类、治理路径、政策建议、执行落地角度。
7. 仅输出 JSON，不要输出额外解释、标题或 markdown 代码块。

query: {query}
report_type: {normalized_type}
""".strip()

    raw_result = llm.chat(
        prompt,
        temperature=0.3,
        system_message="你是检索规划专家。",
    )

    rewritten_queries: List[str]
    try:
        json_text = _extract_json_text(raw_result or "")
        parsed: Dict[str, Any] = json.loads(json_text)
        rewritten_queries = _normalize_queries(query, parsed.get("rewritten_queries"))
    except Exception:
        rewritten_queries = _normalize_queries(query, [])

    return {"rewritten_queries": rewritten_queries}
