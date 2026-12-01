# report_generation

基于多智能体协作与文风适配的社论辅助写作工具（毕业论文项目）。

## 代码结构

| 目录 | 内容 |
| --- | --- |
| `webapp/` | Web 界面及服务配置 |
| `modules/` | 检索、观点生成、专家审阅、写作和评测模块 |
| `models_inference/` | 模型调用接口 |
| `prompts/` | 提示词和文风指导 |
| `experiments/`、`tests/` | 实验脚本与测试 |
| `docs/`、`调研报告/` | 项目文档和研究资料 |

## 配置与运行

依赖见 `requirements.txt` 和 `requirements-controller.txt`；模型路径、Elasticsearch 服务和语料路径需按部署环境配置。入口脚本为 `run_clustering_report.sh`、`run_clustering_report_clean.sh` 和 `run_style_guide.sh`。

API 密钥通过环境变量配置，变量名见 `.env.example`（不会自动加载，需自行 export 或由进程管理器注入）。现有服务器也可从不纳入版本管理的 `.runtime/local_secrets.json` 读取配置；环境变量优先。

代码仓库不包含虚拟环境、模型权重、生成报告、专家交互记录和运行数据库。已有服务器上的这些文件保留在原位。

## 原有流程说明

# 报告生成整体流程
## 实时数据处理
1. 将爬取的数据从数据库里收集下来；

2. 对数据进行清洗，将其他语言均翻译成中文；
```
    cd xzy_ReportGenerate
    bash run_translate.sh
```

3. 对收集到并且处理完后的数据，增量式构建elasticsearh index；
```
    cd xzy_ReportGenerate
    bash run_tweet_index.sh
```

## 报告生成实现
1. 基于用户query进行检索，并且聚类；

2. 基于聚类到的关键文本段落，提示不同角色定位的大模型，进行观点生成；

3. 聚合多方观点，优化报告，汇集成最终报告