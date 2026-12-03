# 澎湃社论文风控制 Benchmark（100 篇）

## 文件说明

- `pengpai_shelun_benchmark_100.jsonl`：最终 100 条评测样本。每条包含固定 instruction、结构化 draft、参考标题与正文，以及来源元数据。
- `judge_prompt.txt`：可直接调用 LLM judge 的单 prompt，多维整数 0–5 分，严格 JSON 输出。
- `pengpai_rubric_0_5.md`：全量风格画像、九维评分锚点、权重、门控与使用建议。
- `selection_manifest.jsonl`：1200 条来源数据的完整筛选记录，包含是否入选、排除理由、质量特征与各项透明分数。
- `benchmark_stats.json`：最终集合的年份、议题、长度和质量分布。
- `build_benchmark.py`：确定性构建脚本，可复现当前结果。
- `run_gpt55_baseline.py`：以 GPT-5.5 作为文风控制器的推理脚本，支持并发、断点续跑和失败重试。
- `run_gpt55_judge.py`：用九维 rubric 评审生成结果，并在本地重新计算权重、门控和总分。

## Benchmark 记录格式

```json
{
  "benchmark_id": "pp_editorial_001",
  "instruction": "你是澎湃新闻社论编辑……",
  "input": {
    "topic": "一句话议题",
    "sections": [
      {"id": 1, "function": "事件引入", "draft": "中性事实"}
    ]
  },
  "reference_output": {
    "title": "【社论】……",
    "article": "参考正文"
  },
  "metadata": {
    "contId": "……",
    "url": "……",
    "pubTime": "……",
    "theme": "……",
    "tags": [],
    "content_length": 1000
  }
}
```

`reference_output` 只用于离线评审，不应传给待测生成模型。待测模型的输入应是 `instruction` 加序列化后的 `input`。

## 构建方法

筛选分为四层：

1. 数据完整性：1200 条均成功解析，`contId` 和正文无重复。
2. 硬门槛：仅保留标准【社论】；正文 900–1400 字且至少 14 句；draft 为 6–7 节并同时具备引入、分析、收束功能；功能标签合法；draft 数字可在原文追溯；排除编辑署名/抓取残留。
3. 透明质量分：分别评价原社论的事件开篇、论证推进、证据具体性、建议与收束、克制语体、句式体量，以及 draft 的结构、功能覆盖、原文扎根度与中性程度。
4. 代表性选择：保持合格池的年份分布，并用议题缺口奖励与标题相似度惩罚减少题材扎堆。最终集合覆盖 2021–2026 年和 11 类公共议题。

复现命令：

```bash
python benchmark/build_benchmark.py
```

当前结果：来源 1200 条，915 条通过硬门槛，最终选 100 条；参考正文平均 1110.71 字；透明质量分均值 91.600，范围 86.763–97.705。详细分布见 `benchmark_stats.json`。

## GPT-5.5 baseline 推理

脚本只把 `instruction` 和 `input` 发送给 GPT-5.5，绝不会把 `reference_output` 放入模型请求。API 密钥从环境变量读取，不写入代码：

```bash
export AIGC_API_KEY='你的密钥'
python benchmark/run_gpt55_baseline.py --workers 8
```

默认结果写入 `benchmark/results/gpt-5.5_generations.jsonl`。脚本以 `benchmark_id` 判断已完成样本，因此中断后执行同一命令即可续跑。快速测试一条：

```bash
python benchmark/run_gpt55_baseline.py \
  --limit 1 \
  --output benchmark/results/gpt-5.5_smoke.jsonl \
  --failures benchmark/results/gpt-5.5_smoke_failures.jsonl
```

生成完成后运行单轮 rubric 评审：

```bash
python benchmark/run_gpt55_judge.py --workers 8
```

逐篇评审保存至 `benchmark/results/gpt-5.5_judgments.jsonl`，汇总保存至 `benchmark/results/gpt-5.5_baseline_summary.json`。当前评审以 GPT-5.5 同时担任生成器和 judge，只适合作为初始 baseline；论文正式结果建议增加异模型 judge 或人工复核。

当前完整实验报告见 `benchmark/results/gpt-5.5_baseline_report.md`。初始自评总分为 93.00/100，但 80/100 篇被指出存在至少一项 draft 未授权扩展，因此不能只报告综合分。

## 防止训练集泄漏

训练集必须排除 `selection_manifest.jsonl` 中 `selected=true` 的全部 `contId`。不要先把 1200 条全部转换成训练格式后再随机切分，否则会把 benchmark 参考答案泄漏给 SFT。

## 推荐评测流程

1. 只把 `instruction` 和 `input` 发送给待测模型，保存候选文。
2. 把 instruction、input、reference_output.article、候选文填入 `judge_prompt.txt`。
3. 校验 judge JSON 和加权算术，汇总九维均值、最终分、PASS 率、幻觉门控率。
4. 固定 judge 模型与 prompt；关键实验建议双评，分歧过大时第三次裁决。
