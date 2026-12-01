#!/bin/bash

# 运行 tweet_clustering_report_clean.py 的 Bash 脚本
# 用于对 zaobao_paragraphs_new 进行段落聚类分析和报告生成

# ========== 必需参数 ==========
QUERY="韩国经济"  # 查询关键词（必需，请根据实际需求修改）

# ========== 可选参数 ==========
SIZE=200                   # 搜索返回的段落数量
EPS=0.2                     # DBSCAN的eps参数（聚类距离阈值）
MIN_SAMPLES=3               # DBSCAN的min_samples参数（核心点最小邻居数）
HOST="localhost"            # Elasticsearch主机
PORT=9201                   # Elasticsearch端口
INDEX_NAME="zaobao_paragraphs_new"   # Elasticsearch 段落索引名
ARTICLE_INDEX="zaobao_articles"        # Elasticsearch 文章索引名
DISK="/mnt/ecf82360-d01d-4966-b234-c47ea01078db"
MODEL_PATH="${DISK}/hf_home/hub/models--BAAI--bge-large-zh-v1.5/snapshots/79e7739b6ab944e86d6171e44d24c997fc1e0116"
LLM_API_KEY="${LLM_API_KEY:-$(python3 "$(dirname "${BASH_SOURCE[0]}")/modules/runtime_secrets.py" demo)}"

# ========== 执行脚本 ==========
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT="$SCRIPT_DIR/reports"                   # 输出报告 Markdown 目录（可选，不设置则不保存）
REPORT_STYLE="shelun"       # 报告风格: shelun(社论) 或 gongwen(公文)
PYTHON_SCRIPT="$SCRIPT_DIR/tweet_clustering_report_clean.py"

# 检查Python脚本是否存在
if [ ! -f "$PYTHON_SCRIPT" ]; then
    echo "错误: 找不到脚本文件 $PYTHON_SCRIPT"
    exit 1
fi

# 构建命令
CMD="python $PYTHON_SCRIPT --query \"$QUERY\""

# 添加可选参数
if [ -n "$SIZE" ]; then
    CMD="$CMD --size $SIZE"
fi

if [ -n "$EPS" ]; then
    CMD="$CMD --eps $EPS"
fi

if [ -n "$MIN_SAMPLES" ]; then
    CMD="$CMD --min_samples $MIN_SAMPLES"
fi

if [ -n "$HOST" ]; then
    CMD="$CMD --host \"$HOST\""
fi

if [ -n "$PORT" ]; then
    CMD="$CMD --port $PORT"
fi

if [ -n "$INDEX_NAME" ]; then
    CMD="$CMD --index_name \"$INDEX_NAME\""
fi

if [ -n "$ARTICLE_INDEX" ]; then
    CMD="$CMD --article_index \"$ARTICLE_INDEX\""
fi

if [ -n "$MODEL_PATH" ]; then
    CMD="$CMD --model_path \"$MODEL_PATH\""
fi

if [ -n "$LLM_API_KEY" ]; then
    CMD="$CMD --llm_api_key \"$LLM_API_KEY\""
fi

if [ -n "$OUTPUT" ]; then
    CMD="$CMD --output \"$OUTPUT\""
fi

if [ -n "$REPORT_STYLE" ]; then
    CMD="$CMD --report_style \"$REPORT_STYLE\""
fi

# 打印执行信息
echo "=========================================="
echo "Tweet聚类和报告生成"
echo "=========================================="
echo "查询关键词: $QUERY"
echo "搜索数量: $SIZE"
echo "聚类参数: eps=$EPS, min_samples=$MIN_SAMPLES"
echo "报告风格: $REPORT_STYLE"
echo "Elasticsearch: $HOST:$PORT/$INDEX_NAME"
if [ -n "$OUTPUT" ]; then
    echo "输出文件: $OUTPUT"
fi
echo "=========================================="
echo ""

# 执行命令
eval $CMD

# 检查执行结果
if [ $? -eq 0 ]; then
    echo ""
    echo "脚本执行完成！"
else
    echo ""
    echo "脚本执行失败，请检查错误信息。"
    exit 1
fi

