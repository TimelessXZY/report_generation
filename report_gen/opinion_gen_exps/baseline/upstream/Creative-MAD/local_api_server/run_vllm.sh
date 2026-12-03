#!/bin/bash

MODEL_PATH=Qwen/Qwen3-8B
MODEL_NAME=Qwen/Qwen3-8B
PORT=8006
API_KEY=token-vllm
TENSOR_PARALLEL_SIZE=1 # increase when model is too large, cannot fit weight into one GPU
DATA_PARALLEL_SIZE=1 # increase when we want to increase the throughput
MAX_MODEL_LEN=32768

nohup python3 -m vllm.entrypoints.openai.api_server --served-model-name $MODEL_NAME --model $MODEL_PATH --trust-remote-code --data_parallel_size $DATA_PARALLEL_SIZE --tensor_parallel_size $TENSOR_PARALLEL_SIZE --port $PORT --max-model-len $MAX_MODEL_LEN --gpu-memory-utilization 0.9 --api-key $API_KEY > log_vllm.txt &

# to stop the server, you can use: pkill -f "vllm.entrypoints.openai.api_server"