#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Web 应用统一配置。

所有参数均可通过环境变量覆盖，默认值与项目已有脚本
（run_clustering_report_clean.sh / run_style_guide.sh）保持一致，
以便 Web 端与命令行行为统一。
"""

from modules.runtime_secrets import get_api_key
import glob
import os
from pathlib import Path

# 项目根目录（xzy_ReportGenerate/）
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_qwen_tokenizer() -> str:
    """
    解析本地 Qwen2.5 tokenizer 快照路径（与 Qwen2.5-72B 同一 tokenizer 体系），
    用于在写作模版生成前做精确的 token 数检测。找不到则返回空串（回退到字符估算）。
    """
    candidates = [
        "/mnt/ecf82360-d01d-4966-b234-c47ea01078db/hf_home/hub/"
        "models--Qwen--Qwen2.5-7B-Instruct/snapshots/*",
        "/mnt/ecf82360-d01d-4966-b234-c47ea01078db/hf_home/hub/"
        "models--Qwen--Qwen2.5-3B-Instruct/snapshots/*",
        "/mnt/ecf82360-d01d-4966-b234-c47ea01078db/hf_home/hub/"
        "models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*",
    ]
    for pattern in candidates:
        snaps = sorted(glob.glob(pattern))
        if snaps:
            return snaps[0]
    return ""

# ----------------------------------------------------------------------------
# Elasticsearch
# ----------------------------------------------------------------------------
ES_HOST = os.environ.get("RG_ES_HOST", "localhost")
ES_PORT = int(os.environ.get("RG_ES_PORT", "9201"))

# 段落索引与文章索引
PARAGRAPH_INDEX = os.environ.get("RG_PARAGRAPH_INDEX", "zaobao_paragraphs_new")
ARTICLE_INDEX = os.environ.get("RG_ARTICLE_INDEX", "zaobao_articles")

# ----------------------------------------------------------------------------
# 向量模型
# ----------------------------------------------------------------------------
MODEL_PATH = os.environ.get(
    "RG_MODEL_PATH",
    str(PROJECT_ROOT / ".runtime" / "bge-large-zh-v1.5")
    if (PROJECT_ROOT / ".runtime" / "bge-large-zh-v1.5" / "model.safetensors").exists() else
    "/mnt/ecf82360-d01d-4966-b234-c47ea01078db/hf_home/hub/"
    "models--BAAI--bge-large-zh-v1.5/snapshots/"
    "79e7739b6ab944e86d6171e44d24c997fc1e0116",
)

# ----------------------------------------------------------------------------
# 统一大模型 API（报告生成与文风模版共用）
# 优先读取 RG_LLM_*；兼容旧变量 RG_REPORT_LLM_* / RG_STYLE_LLM_*
# ----------------------------------------------------------------------------
_LLM_MODEL_DEFAULT = "Qwen/Qwen2.5-72B-Instruct"
_LLM_API_KEY_DEFAULT = get_api_key("default")
_LLM_API_URL_DEFAULT = "https://api.siliconflow.cn/v1"


def _llm_env(primary: str, *fallback_keys: str, default: str = "") -> str:
    """按优先级读取环境变量，首个非空值生效。"""
    for key in (primary, *fallback_keys):
        value = os.environ.get(key)
        if value:
            return value
    return default


LLM_MODEL = _llm_env(
    "RG_LLM_MODEL", "RG_REPORT_LLM_MODEL", "RG_STYLE_LLM_MODEL",
    default=_LLM_MODEL_DEFAULT,
)
LLM_API_KEY = _llm_env(
    "RG_LLM_API_KEY", "RG_REPORT_LLM_API_KEY", "RG_STYLE_LLM_API_KEY",
    default=_LLM_API_KEY_DEFAULT,
)
LLM_API_URL = _llm_env(
    "RG_LLM_API_URL", "RG_REPORT_LLM_API_URL", "RG_STYLE_LLM_API_URL",
    default=_LLM_API_URL_DEFAULT,
)

# 报告生成 / 文风模版均引用同一套配置
REPORT_LLM_MODEL = LLM_MODEL
REPORT_LLM_API_KEY = LLM_API_KEY
REPORT_LLM_API_URL = LLM_API_URL

STYLE_LLM_MODEL = LLM_MODEL
STYLE_LLM_API_KEY = LLM_API_KEY
STYLE_LLM_API_URL = LLM_API_URL

# 写作模版生成的上下文 token 预算控制
# 模型最大上下文长度（Qwen2.5 系列为 32768）
STYLE_MODEL_MAX_TOKENS = int(os.environ.get("RG_STYLE_MODEL_MAX_TOKENS", "32768"))
# 为模型输出与对话模板预留的 token 数（输入 prompt 不应占满整个上下文）
STYLE_OUTPUT_RESERVE_TOKENS = int(os.environ.get("RG_STYLE_OUTPUT_RESERVE_TOKENS", "2000"))
# 本地 Qwen tokenizer 路径，用于精确 token 计数（留空则回退到字符估算）
STYLE_TOKENIZER_PATH = os.environ.get("RG_STYLE_TOKENIZER_PATH", _resolve_qwen_tokenizer())

# 文风样本根目录与输出目录
STYLE_ARTICLES_ROOT = Path(
    os.environ.get(
        "RG_STYLE_ARTICLES_ROOT",
        "/mnt/ecf82360-d01d-4966-b234-c47ea01078db/shelun_articles/template",
    )
)
STYLE_OUTPUT_DIR = Path(
    os.environ.get(
        "RG_STYLE_OUTPUT_DIR",
        str(PROJECT_ROOT / "prompts" / "generated_style_prompts"),
    )
)

# ----------------------------------------------------------------------------
# 报告检索/聚类参数默认值
# ----------------------------------------------------------------------------
DEFAULT_SIZE = int(os.environ.get("RG_DEFAULT_SIZE", "200"))
DEFAULT_EPS = float(os.environ.get("RG_DEFAULT_EPS", "0.2"))
DEFAULT_MIN_SAMPLES = int(os.environ.get("RG_DEFAULT_MIN_SAMPLES", "3"))

# 报告输出目录
REPORTS_DIR = PROJECT_ROOT / "reports"
