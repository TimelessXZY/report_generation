# 全100题：全新GPU LoRA推理与冻结harness评测

100题全部重新生成LoRA文章，未复用历史LoRA输出；使用BF16、GPU、贪心解码，harness及评分prompt冻结，不进行RSI搜索。

| 系统 | 题数 | 均分 |
|---|---:|---:|
| 新LoRA原文 | 100 | 92.69 |
| 新LoRA + 冻结harness | 100 | 92.54 |
| GPT静态历史输出，同裁判重新评分 | 100 | 95.49 |

相对同批新LoRA原文：-0.15分；配对bootstrap 95%区间[-0.86, 0.54]；胜/平/负=14/69/17。

实际改文60/100；补丁状态：`{"accepted": 60, "patch_rejected": 29, "verification_rejected": 9, "audit_rejected": 1, "no_change": 1}`。

裁判为Qwen/Qwen2.5-72B-Instruct；不同于历史GPT裁判，不能把本次均分直接减去历史87.70或93.00。包含之前开发题，因此这是冻结策略的全量描述性评测。

API请求尝试503次，成功456次，失败47次；已知实际token 1,902,044。只使用SiliconFlow，不请求历史内部网关。

逐题生成/评分已按原benchmark结构导出至 `../benchmark/results/`，路径见本目录 `export_manifest.json`。完整核查、补丁、复核和回退轨迹在 `items/`。
