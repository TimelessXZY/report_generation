#!/bin/bash
# =============================================================================
# 文风总结写作指导生成 启动脚本
#
# 读取 shelun_articles/template/<SOURCE>/ 下的社论文章，
# 由大模型提炼文风，生成写作指导提示词到 prompts/ 目录。
#
# 对应 Python 入口: generate_style_guide.py
#
# 用法:
#   bash run_style_guide.sh              # 使用下方 SOURCE 配置
#   bash run_style_guide.sh pengpai      # 命令行覆盖来源（澎湃）
#   bash run_style_guide.sh zaobao       # 命令行覆盖来源（联合早报）
# =============================================================================

set -euo pipefail

# -----------------------------------------------------------------------------
# 配置
# -----------------------------------------------------------------------------
# 来源子文件夹: pengpai(澎湃) | zaobao(联合早报) | 其他自定义子文件夹名
SOURCE="${1:-pengpai}"

# 社论样本根目录
ARTICLES_ROOT="/mnt/ecf82360-d01d-4966-b234-c47ea01078db/shelun_articles/template"

# 参考模板 prompt 名（prompts/<名>.txt）
REFERENCE_PROMPT="shelun_report_prompt"

# 参与分析的最大文章数（0 表示不限制）
MAX_ARTICLES=40

# 每篇参与分析的最大字符数
MAX_CHARS_PER_ARTICLE=1600

# 生成温度
TEMPERATURE=0.3

# 大模型密钥：优先环境变量 LLM_API_KEY，否则用下方值（留空则用 Python 内默认值）
LLM_API_KEY="${LLM_API_KEY:-$(python3 "$(dirname "${BASH_SOURCE[0]}")/modules/runtime_secrets.py" default)}"

# 大模型配置
LLM_MODEL="Qwen/Qwen2.5-72B-Instruct"
LLM_API_URL="https://api.siliconflow.cn/v1"

# Python 解释器
PYTHON="${PYTHON:-python}"

# =============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_SCRIPT="$SCRIPT_DIR/generate_style_guide.py"
PROMPTS_DIR="$SCRIPT_DIR/prompts"

# 输出目录（生成文件为 <OUTPUT_DIR>/shelun_style_guide_<SOURCE>.txt）
OUTPUT_DIR="$SCRIPT_DIR/prompts/generated_style_prompts"

if [[ ! -f "$PYTHON_SCRIPT" ]]; then
    echo "错误: 找不到 $PYTHON_SCRIPT"
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

if [[ ! -d "$ARTICLES_ROOT/$SOURCE" ]]; then
    echo "错误: 来源文件夹不存在: $ARTICLES_ROOT/$SOURCE"
    echo "可用来源:"
    ls -1 "$ARTICLES_ROOT" 2>/dev/null | sed 's/^/  - /' || echo "  (根目录不存在)"
    exit 1
fi

# -----------------------------------------------------------------------------
# 组装命令
# -----------------------------------------------------------------------------
CMD=("$PYTHON" "$PYTHON_SCRIPT"
    "--source" "$SOURCE"
    "--articles_root" "$ARTICLES_ROOT"
    "--reference_prompt" "$REFERENCE_PROMPT"
    "--max_articles" "$MAX_ARTICLES"
    "--max_chars_per_article" "$MAX_CHARS_PER_ARTICLE"
    "--temperature" "$TEMPERATURE"
    "--llm_model" "$LLM_MODEL"
    "--llm_api_url" "$LLM_API_URL"
)
[[ -n "${LLM_API_KEY:-}" ]] && CMD+=(--llm_api_key "$LLM_API_KEY")
[[ -n "${OUTPUT_DIR:-}" ]] && CMD+=(--output "$OUTPUT_DIR")

echo "=========================================="
echo "文风总结写作指导生成"
echo "=========================================="
echo "来源:        $SOURCE"
echo "样本目录:    $ARTICLES_ROOT/$SOURCE"
echo "参考模板:    $REFERENCE_PROMPT"
echo "最大文章数:  $MAX_ARTICLES"
echo "输出目录:    $OUTPUT_DIR"
echo "=========================================="
echo ""
echo "执行: ${CMD[*]}"
echo ""

cd "$SCRIPT_DIR"
"${CMD[@]}"
EXIT_CODE=$?

echo ""
if [[ $EXIT_CODE -eq 0 ]]; then
    echo "=========================================="
    echo "执行成功"
    echo "提示词已生成至: $OUTPUT_DIR/shelun_style_guide_${SOURCE}.txt"
    echo "=========================================="
else
    echo "执行失败 (exit $EXIT_CODE)"
    exit $EXIT_CODE
fi
