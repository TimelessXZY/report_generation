#!/bin/bash
# =============================================================================
# Tweet 聚类 + 论点专家审阅 + 报告生成 启动脚本
#
# 对应 Python 入口: tweet_clustering_report.py
# 专家审阅说明:    modules/argument_review/README.md
#
# 用法:
#   bash run_clustering_report.sh                    # 使用下方 RUN_MODE 配置
#   bash run_clustering_report.sh interactive        # 命令行覆盖 RUN_MODE
#   bash run_clustering_report.sh -h                 # 查看模式说明
# =============================================================================

set -euo pipefail

# -----------------------------------------------------------------------------
# 运行模式（与 README 五种模式一一对应）
# -----------------------------------------------------------------------------
#   default              模式一：无交互，一键生成报告
#   interactive          模式二：专家交互审阅 → continue 后生成报告
#   review_only          模式三：仅论点审阅，保存 JSON，不生成最终报告
#   continue_report      模式四：从 LOAD_REVIEW 会话继续生成报告
#   continue_interactive 模式四+：加载会话后可再编辑，再生成报告
#   resume_review        模式五：仅重新打开已有会话审阅
RUN_MODE="${1:-default}"

# 审阅会话 JSON（continue_* / resume_review 必填）
# 可为相对本项目根目录的路径，如: review_sessions/review_中韩关系_shelun_xxx.json
LOAD_REVIEW=""

# -----------------------------------------------------------------------------
# 检索与聚类
# -----------------------------------------------------------------------------
QUERY="新加坡人工智能行业发展与前景"
SIZE=200
EPS=0.2
MIN_SAMPLES=3
HOST="localhost"
PORT=9201
INDEX_NAME="zaobao_paragraphs_new"
ARTICLE_INDEX="zaobao_articles"
DISK="/mnt/ecf82360-d01d-4966-b234-c47ea01078db"
MODEL_PATH="${DISK}/hf_home/hub/models--BAAI--bge-large-zh-v1.5/snapshots/79e7739b6ab944e86d6171e44d24c997fc1e0116"

# 大模型密钥：优先读环境变量 LLM_API_KEY，否则使用下方配置（留空则用 Python 内默认值）
LLM_API_KEY="${LLM_API_KEY:-$(python3 "$(dirname "${BASH_SOURCE[0]}")/modules/runtime_secrets.py" default)}"


# -----------------------------------------------------------------------------
# 报告输出
# -----------------------------------------------------------------------------
REPORT_STYLE="shelun"   # shelun | gongwen
OUTPUT=""
# review_only / resume_review 可不设置 OUTPUT

# -----------------------------------------------------------------------------
# Python 解释器（可改为 conda/venv 下的 python 绝对路径）
# -----------------------------------------------------------------------------
PYTHON="python"

# =============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_SCRIPT="$SCRIPT_DIR/tweet_clustering_report.py"
REVIEW_SESSIONS_DIR="$SCRIPT_DIR/review_arguements"

# 若未在顶部设置 OUTPUT，默认指向 reports 目录
if [ -z "${OUTPUT:-}" ]; then
    OUTPUT="$SCRIPT_DIR/reports"
fi

# -----------------------------------------------------------------------------
# 帮助
# -----------------------------------------------------------------------------
show_help() {
    cat <<'EOF'
Tweet 聚类报告启动脚本 — 运行模式说明

  bash run_clustering_report.sh [RUN_MODE]

RUN_MODE（可选，默认 default）:
  default              检索+聚类+论点生成+直接出报告（无专家交互）
  interactive          检索+聚类+论点生成+专家交互+出报告
  review_only          检索+聚类+论点生成+专家交互，仅保存审阅 JSON
  continue_report      从 LOAD_REVIEW 继续生成报告（跳过检索/聚类）
  continue_interactive 加载会话，可再编辑，再生成报告
  resume_review        仅重新打开 LOAD_REVIEW 做专家审阅

使用前请编辑本脚本中的变量:
  QUERY, LOAD_REVIEW, REPORT_STYLE, SIZE, LLM_API_KEY 等

详细交互命令（list/show/edit/continue）见:
  modules/argument_review/README.md
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    show_help
    exit 0
fi

# 第一个参数若是已知模式名则已赋给 RUN_MODE；否则 RUN_MODE 保持 default
if [[ -n "${1:-}" && "$1" != "$RUN_MODE" ]]; then
    case "$1" in
        default|interactive|review_only|continue_report|continue_interactive|resume_review)
            RUN_MODE="$1"
            ;;
    esac
fi

# -----------------------------------------------------------------------------
# 校验
# -----------------------------------------------------------------------------
if [[ ! -f "$PYTHON_SCRIPT" ]]; then
    echo "错误: 找不到 $PYTHON_SCRIPT"
    exit 1
fi

case "$RUN_MODE" in
    default|interactive|review_only|continue_report|continue_interactive|resume_review) ;;
    *)
        echo "错误: 未知 RUN_MODE=$RUN_MODE"
        show_help
        exit 1
        ;;
esac

resolve_review_path() {
    local p="$1"
    if [[ -z "$p" ]]; then
        return 1
    fi
    if [[ -f "$p" ]]; then
        echo "$(cd "$(dirname "$p")" && pwd)/$(basename "$p")"
        return 0
    fi
    if [[ -f "$SCRIPT_DIR/$p" ]]; then
        echo "$SCRIPT_DIR/$p"
        return 0
    fi
    return 1
}

case "$RUN_MODE" in
    continue_report|continue_interactive|resume_review)
        if [[ -z "$LOAD_REVIEW" ]]; then
            echo "错误: RUN_MODE=$RUN_MODE 时必须设置 LOAD_REVIEW"
            echo "示例: LOAD_REVIEW=\"review_sessions/review_${QUERY}_${REPORT_STYLE}_xxx.json\""
            exit 1
        fi
        RESOLVED_REVIEW="$(resolve_review_path "$LOAD_REVIEW" || true)"
        if [[ -z "${RESOLVED_REVIEW:-}" ]]; then
            echo "错误: 找不到审阅会话文件: $LOAD_REVIEW"
            echo "目录: $REVIEW_SESSIONS_DIR"
            exit 1
        fi
        LOAD_REVIEW="$RESOLVED_REVIEW"
        ;;
esac

# -----------------------------------------------------------------------------
# 组装命令
# -----------------------------------------------------------------------------
CMD=("$PYTHON" "$PYTHON_SCRIPT" "--query" "$QUERY")

# 检索/聚类（从会话恢复时传参无害，Python 会跳过检索）
[[ -n "${SIZE:-}" ]]           && CMD+=(--size "$SIZE")
[[ -n "${EPS:-}" ]]            && CMD+=(--eps "$EPS")
[[ -n "${MIN_SAMPLES:-}" ]]    && CMD+=(--min_samples "$MIN_SAMPLES")
[[ -n "${HOST:-}" ]]           && CMD+=(--host "$HOST")
[[ -n "${PORT:-}" ]]           && CMD+=(--port "$PORT")
[[ -n "${INDEX_NAME:-}" ]]     && CMD+=(--index_name "$INDEX_NAME")
[[ -n "${ARTICLE_INDEX:-}" ]]  && CMD+=(--article_index "$ARTICLE_INDEX")
[[ -n "${MODEL_PATH:-}" ]]     && CMD+=(--model_path "$MODEL_PATH")
[[ -n "${LLM_API_KEY:-}" ]]    && CMD+=(--llm_api_key "$LLM_API_KEY")
[[ -n "${REPORT_STYLE:-}" ]]   && CMD+=(--report_style "$REPORT_STYLE")

case "$RUN_MODE" in
    default) ;;
    interactive)          CMD+=(--interactive) ;;
    review_only)          CMD+=(--interactive --review-only) ;;
    continue_report)      CMD+=(--load-review "$LOAD_REVIEW") ;;
    continue_interactive) CMD+=(--load-review "$LOAD_REVIEW" --interactive) ;;
    resume_review)        CMD+=(--load-review "$LOAD_REVIEW" --interactive --review-only) ;;
esac

# 仅最终出报告的模式附加 OUTPUT
case "$RUN_MODE" in
    review_only|resume_review) ;;
    *)
        [[ -n "${OUTPUT:-}" ]] && CMD+=(--output "$OUTPUT")
        ;;
esac

mode_label() {
    case "$1" in
        default)              echo "模式一：默认一键出报告" ;;
        interactive)          echo "模式二：专家交互审阅后出报告" ;;
        review_only)          echo "模式三：仅论点审阅（保存 JSON）" ;;
        continue_report)      echo "模式四：从会话继续出报告" ;;
        continue_interactive) echo "模式四+：加载会话可再编辑后出报告" ;;
        resume_review)        echo "模式五：仅重新打开会话审阅" ;;
    esac
}

# -----------------------------------------------------------------------------
# 执行前信息
# -----------------------------------------------------------------------------
echo "=========================================="
echo "Tweet 聚类 / 论点专家审阅 / 报告生成"
echo "=========================================="
echo "运行模式:     $RUN_MODE"
echo "说明:         $(mode_label "$RUN_MODE")"
echo "查询关键词:   $QUERY"
echo "报告风格:     $REPORT_STYLE"
echo "Python:       $PYTHON_SCRIPT"
if [[ -n "${LOAD_REVIEW:-}" ]]; then
    echo "审阅会话:     $LOAD_REVIEW"
fi
case "$RUN_MODE" in
    continue_report|continue_interactive|resume_review)
        echo "流程:         跳过检索与聚类，使用会话中已审阅论点"
        ;;
    *)
        echo "检索数量:     $SIZE"
        echo "聚类参数:     eps=$EPS, min_samples=$MIN_SAMPLES"
        echo "Elasticsearch: $HOST:$PORT / $INDEX_NAME"
        ;;
esac
case "$RUN_MODE" in
    review_only|resume_review)
        echo "审阅输出:     $REVIEW_SESSIONS_DIR/"
        ;;
    *)
        [[ -n "${OUTPUT:-}" ]] && echo "报告输出:     $OUTPUT"
        ;;
esac
if [[ "$RUN_MODE" == "interactive" || "$RUN_MODE" == "review_only" ]]; then
    echo ""
    echo "进入交互后提示符为: 专家审阅>"
    echo "常用命令: list | show cluster_0 | edit | approve | continue | save"
    echo "完整说明: modules/argument_review/README.md"
fi
echo "=========================================="
echo ""
echo "执行: ${CMD[*]}"
echo ""

# -----------------------------------------------------------------------------
# 执行
# -----------------------------------------------------------------------------
"${CMD[@]}"
EXIT_CODE=$?

echo ""
if [[ $EXIT_CODE -eq 0 ]]; then
    echo "=========================================="
    echo "执行成功"
    echo "=========================================="
    case "$RUN_MODE" in
        review_only|resume_review)
            echo "下一步（生成报告）:"
            echo "  1. 编辑本脚本: RUN_MODE=continue_report"
            echo "  2. 设置 LOAD_REVIEW 为上方输出的 JSON 路径"
            echo "  3. 再次运行: bash run_clustering_report.sh continue_report"
            ;;
        interactive)
            echo "若已 continue，报告应已写入: $OUTPUT"
            ;;
    esac
else
    echo "执行失败 (exit $EXIT_CODE)"
    exit $EXIT_CODE
fi
