# 全100题GPU推理与冻结harness评测报告

本轮用本地LoRA v2重新生成全部100题，随后应用上一轮冻结的一轮修订harness，并按同一Qwen72B裁判评测三组文章。未进行新的策略搜索。

| 系统 | 题数 | 均分 |
|---|---:|---:|
| 新LoRA原文 | 100 | 92.69 |
| 新LoRA＋冻结harness | 100 | 92.54 |
| 静态GPT历史输出，重新评分 | 100 | 95.49 |

harness相对同一批新LoRA：-0.15分，配对bootstrap 95%区间[-0.86, 0.54]，胜/平/负=14/69/17。

## 九维表现

| 维度 | 新LoRA | 加harness | 静态GPT |
|---|---:|---:|---:|
| D1_content_coverage | 4.19 | 4.13 | 4.38 |
| D2_factual_grounding | 4.93 | 4.92 | 4.98 |
| D3_opening_and_focus | 4.98 | 5.00 | 4.99 |
| D4_editorial_structure | 4.45 | 4.42 | 4.76 |
| D5_reasoning_and_evidence | 4.33 | 4.34 | 4.48 |
| D6_pengpai_register | 4.69 | 4.73 | 4.91 |
| D7_intra_article_consistency | 4.99 | 5.00 | 5.00 |
| D8_ending | 4.32 | 4.26 | 4.46 |
| D9_language_quality | 4.99 | 5.00 | 5.00 |

## 解释边界

这是新裁判下的全量成绩，不能直接与历史GPT裁判的87.70／93.00相减。全部100题也包含之前开发题，不能称全新独立测试。编辑、复核和主评使用同一Qwen72B，仍有共同漏检与偏好风险。

实际改文60/100；其余保留原LoRA文章。逐题补丁状态：`{"accepted": 60, "patch_rejected": 29, "verification_rejected": 9, "audit_rejected": 1, "no_change": 1}`。

## 推理与成本

GPU推理使用BF16、无量化、贪心解码，batch_size=8，100篇累计68,644个输出tokens，生成用时约365.1秒，没有输出截断。原报告服务已恢复并通过HTTP200检查。

标准生成记录的inference耗时/usage描述LoRA批量生成。harness的额外远程核查、复核及评测调用单独记入本轮API账本，不能把LoRA批次耗时当作端到端harness延迟。

运行中第80题编辑回复持续为非法JSON，十次回复均留档；补齐格式失败回退处理后，再次两次格式失败仍保留LoRA原文，标记audit_rejected/needs_review并正常纳入100题评分。此处变更了错误处理，未改变提示词、解码或评分规则。旧代理中断造成的连接失败也全部保留账本，恢复当前环境代理后断点继续。

API请求尝试503次；已知成功调用tokens为1,902,044。失败与取消请求计费未知，预算中保守保留完整预留。限流后采用退避，曾停止额外对照worker以降低并发。

## 标准结果文件

- 新LoRA原文：`Qwen2.5-7B-Instruct-pengpai-lora-v2-fresh-greedy-20261017_generations.jsonl`；`Qwen2.5-7B-Instruct-pengpai-lora-v2-fresh-greedy-20261017_judgments.jsonl`；`Qwen2.5-7B-Instruct-pengpai-lora-v2-fresh-greedy-20261017_baseline_summary.json`。
- 新LoRA＋冻结harness：`Qwen2.5-7B-Instruct-pengpai-lora-v2-harness-fixed-v1-fresh-greedy-20261017_generations.jsonl`；`Qwen2.5-7B-Instruct-pengpai-lora-v2-harness-fixed-v1-fresh-greedy-20261017_judgments.jsonl`；`Qwen2.5-7B-Instruct-pengpai-lora-v2-harness-fixed-v1-fresh-greedy-20261017_baseline_summary.json`。
- 静态GPT历史输出，重新评分：`gpt-5.5-static-rejudged-qwen72-20261017_generations.jsonl`；`gpt-5.5-static-rejudged-qwen72-20261017_judgments.jsonl`；`gpt-5.5-static-rejudged-qwen72-20261017_baseline_summary.json`。

全部标准JSON位于本报告同目录benchmark/results；完整逐题轨迹位于rsi_writing_agents/runs/full_100_gpu_v1/items。
