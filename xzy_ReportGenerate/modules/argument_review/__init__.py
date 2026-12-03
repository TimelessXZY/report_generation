#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
论点分析与专家交互审阅模块。

工作流：
1. ArgumentAnalyzer — 基于聚类代表样本生成结构化论点与证据
2. ExpertReviewSession — 展示审阅结果，支持专家编辑主题/论点并补充观点
3. ArgumentFormatter — 将审阅结果转为下游报告生成所需的 clusters 结构
"""

from .analyzer import ArgumentAnalyzer
from .expert_session import ExpertReviewSession
from .formatter import ArgumentFormatter
from .models import (
    DIMENSION_ORDER,
    DIMENSION_TITLES,
    ClusterArgumentReview,
    ReviewSession,
    Viewpoint,
)
from .session_store import ReviewSessionStore

__all__ = [
    "ArgumentAnalyzer",
    "ExpertReviewSession",
    "ArgumentFormatter",
    "ReviewSessionStore",
    "ClusterArgumentReview",
    "ReviewSession",
    "Viewpoint",
    "DIMENSION_ORDER",
    "DIMENSION_TITLES",
]
