#!/bin/bash

# 运行 tweet_es_index.py 的简化 Bash 脚本
cd /data/xzy_ReportGenerate

DATA_DIR="tweets"
OUTPUT_STATS_DIR="tweets_stats"
HOST="localhost"
PORT=9201
INDEX_NAME="tweets_index"
BATCH=1000
LIMIT=0
CONTINUE_FROM=0
MODEL_PATH="/data/models/bge-large-zh-v1.5"

python tweet_es_index.py \
    --data_dir "$DATA_DIR" \
    --output_stats_dir "$OUTPUT_STATS_DIR" \
    --host "$HOST" \
    --port "$PORT" \
    --index_name "$INDEX_NAME" \
    --batch "$BATCH" \
    --limit "$LIMIT" \
    --continue_from "$CONTINUE_FROM" \
    --model_path "$MODEL_PATH" \
    --update

