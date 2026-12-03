#!/bin/bash

# 运行 translate_non_cn.py 的简化 Bash 脚本


INPUT_DIR="/data/xzy_ReportGenerate/tweets" # 输入处理文件的文件夹
# OUTPUT_DIR = "/mnt/ecf82360-d01d-4966-c47ea01078db/hf_home/xzy_ReportGenerate/tweets_translated" # 输出翻译文件的文件夹路径
# SUFFIX="_translated" # 输出翻译文件的后缀
# --overwrite # 覆写原始文件指令


python3 translate_non_cn.py \
    --data_dir "$INPUT_DIR" \
    --overwrite
