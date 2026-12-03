# 冻结harness与LoRA v2：全100题推理和评测

日期：2026-10-17。本轮按用户要求评测完整100题，不再搜索或调整策略。

## 固定内容

- 数据为 `../benchmark/pengpai_shelun_benchmark_100.jsonl` 的全部100个唯一ID，原草稿不改动。
- 写作模型为本地Qwen2.5-7B-Instruct及LoRA v2；BF16、无量化、贪心解码、输入最多2048 tokens、输出最多2048 tokens，禁止静默截断输入。
- harness逐字使用 `runs/pilot_v2/frozen_candidate.json` 的config：一轮核查编辑，最多10个句子补丁、触及比例35%，固定复核，失败则回退。
- 没有模型训练、meta提案、候选选择，也不依据本轮评分修改文章。Task只收到草稿和新LoRA文章，基线评分不会传回Task。

## GPU运行与服务恢复

开始时曾尝试CPU批量生成；用户随后要求暂停报告服务并使用GPU。CPU试验独立留档，没有将其输出混入GPU批次。

按用户明确授权，停止原GPU报告服务进程，释放显存；保留原命令、工作目录和内存中的启动环境。环境值不写文件、不进入日志。守护程序在写作进程退出后自动重启服务，健康检查HTTP200。

实际完成100篇全新GPU输出，batch_size=8，设备cuda:0，无输出截断，GPU生成累计约365.1秒。原始逐题结果和writer manifest位于 `runs/full_100_gpu_v1/`。服务已恢复，模型可在后续业务请求时重新加载。

## 三组全量对照

1. 本轮全新GPU LoRA原文，100篇。
2. 对上述同一批文章应用冻结harness后的最终版本，100篇。
3. 历史保存的GPT文章，100篇，仅作为静态对照重新评分；不请求GPT服务。

三组均使用同一Qwen2.5-72B裁判和原judge_prompt，temperature=0、thinking关闭；本地重算九维加权和门控。相同文章、相同prompt的评审共享同一响应，避免对原样回退文章重复计费及引入额外评分随机性。不导入上一轮pilot的API缓存。

新裁判不同于历史GPT裁判；新LoRA解码也不同于历史temperature=0.7采样，因此不能把本次总分直接减去历史87.70或93.00。有效增益比较是本轮同题同裁判下的harness与新LoRA原文之差。

全部100题包含之前参与开发的题目，因此全量结果是冻结策略的描述性benchmark表现，不冒充全新独立测试。原内部holdout成绩保留，不覆盖。

## API预算和容错

全量任务独立预算：最多600次请求尝试、350万已知实际token加失败/在途预留；上一轮260次预算记录保持不变。只允许SiliconFlow，所有请求、真实用量、失败、重试均写账本。

固定两线程流水处理，限流退避及熔断，逐题断点续跑。只有完整100题全部取得结果才计算全量均分；不丢弃失败、低分或原样回退的题目。

## 结果存放

运行轨迹：`runs/full_100_gpu_v1/items/<benchmark_id>/`，包含LoRA评分、核查/补丁/复核、harness最终评分、静态GPT评分。

用户要求的标准结果另存至 `../benchmark/results/`，前缀如下，不覆盖原来的历史结果：

- `Qwen2.5-7B-Instruct-pengpai-lora-v2-fresh-greedy-20261017`
- `Qwen2.5-7B-Instruct-pengpai-lora-v2-harness-fixed-v1-fresh-greedy-20261017`
- `gpt-5.5-static-rejudged-qwen72-20261017`

对应 `*_generations.jsonl`、`*_judgments.jsonl`、`*_baseline_summary.json`。生成记录沿用benchmark_id/model/instruction/input/candidate_output/reference_output/metadata/inference结构；汇总沿用原有统计函数，包含均分、中位数、分布、PASS率和九维成绩。参考文章只在保存结果和外部评审时出现，从不传给LoRA或编辑器。

完整报告为 `runs/full_100_gpu_v1/report.md`，配对比较为同目录 `result.json`，导出路径和成本各有独立manifest。

## 基础设施说明

GPU生成实际设备由逐题inference.device、writer_manifest及GPU运行记录确认。脚本最初沿用了CPU字样的内部model标签，标准导出已规范为LoRA v2名称；没有改变文章或推理设备。另补齐了原benchmark汇总格式。执行时源码与修订原因保存在source_initial及evaluation_manifest的基础设施修订记录中，task/评分prompt没有改变。

第80题的编辑回复连续非法JSON，重试未解决，触发逐题失败上限。补齐audit阶段格式失败的回退：现有两次JSON重试失败后保留原文，记录audit_rejected和needs_review，不手动修复输出。该错误处理变更及源码哈希保存在evaluation_manifest中，原始非法回复留档。随后旧代理连接失败导致进程停止；恢复当前环境代理后只重置ProxyError的逐题重试计数，不删除失败事件、不重置API总预算，见runtime_restarts.jsonl。
