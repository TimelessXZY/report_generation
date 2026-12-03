# 文风 LoRA v2 的小规模 RSI harness

全100题GPU新推理已完成，结果见 [full_100_evaluation_report.md](full_100_evaluation_report.md)。同一Qwen72B裁判：新LoRA 92.69、冻结harness 92.54、静态GPT历史文章复评95.49；harness未显示提升。标准生成、逐题评分与汇总JSON已存入 `../benchmark/results/`，历史文件未覆盖。

研究目标是在冻结模型权重的前提下，通过事实核查、局部修订和 task/meta 策略演化提高写作质量。优先阅读 [experiment_results.md](experiment_results.md)；方法和过程见 [research_notes.md](research_notes.md)、[method.md](method.md)、[experiment_log.md](experiment_log.md)、[manual_review.md](manual_review.md)。原始设计见 [hyperagents_style_rsi_design.md](hyperagents_style_rsi_design.md)。

官方代码已固定在 `vendor/HyperAgents`；本地轻量领域适配位于 `rsi/`。本实现不依赖上游的 Docker/机器人/编程评测栈。

## 运行

在当前研究目录执行：

```bash
python -m unittest discover -s tests -v
python -m rsi.experiment --run-dir runs/reproduction --workers 1 --stage split
python -m rsi.experiment --run-dir runs/reproduction --workers 1 --stage smoke
python -m rsi.experiment --run-dir runs/reproduction --workers 1 --stage all
# 独立的两次调用机制探针；不纳入主实验排名
python scripts/meta_self_edit_probe.py
```

API 使用 `RSI_API_KEY`，或导入已有报告项目 `webapp/config.py` 中的配置，不向日志写凭据。只允许 `api.siliconflow.cn`。全研究目录跨进程硬上限 260 次请求、180 万 conservative reserved tokens（包含校准与失败重试）；实际用量及失败写入每个 run 的 `api_ledger.jsonl`。缓存可断点续跑，代码或数据哈希改变后须新建 run 目录。

上面的reproduction是新的输出目录，不覆盖本次实验。260次是本研究目录的累计上限，重跑前先核对剩余额度。成功请求按已知实际token结算，失败/在途保留完整预留；HTTP429会退避，连续两次限流后停止继续请求，等待恢复再断点运行。

```bash
# 独立的新本地 BF16 贪心推理；不卸载现有报告服务模型
CUDA_VISIBLE_DEVICES='' \
  /home/admin2024/repos/xzy_ReportGenerate/.venv/bin/python \
  scripts/local_writer.py --limit 2 \
  --output runs/local_bf16_cpu_smoke/generations.jsonl
```

CPU 推理速度较慢。NF4 实验是单列条件，不能代替 BF16 历史基线；当前显存不足时会直接退出。默认 Anaconda Python 的 torch/CUDA 与本机驱动不匹配，本地模型应使用上面的项目虚拟环境。

## 产物

- `runs/*/split_manifest.json`：固定 ID 划分、数据哈希。
- `runs/*/manifest.json`：源代码及 baseline 指纹、模型、预算。
- `runs/*/<candidate>/config.json`：可修改 task/meta 配置。
- `runs/*/<candidate>/proposal.json`：meta 提案、父代 meta 指纹、假说。
- `runs/*/<candidate>/<split>/*.generation.json`：原文、补丁、审查与回退轨迹。
- `runs/*/<candidate>/<split>/*.json`：候选文、独立九维评分、诊断。
- `runs/*/archive.json`：父子谱系与开发集表现。
- `runs/*/frozen_candidate.json`：读取 holdout 之前冻结的配置。
- `runs/*/result.json`：相同题目、相同裁判下的对照与 bootstrap。

完整评测成功前不报告部分样本均分；没有通过的补丁回退原文，质量状态保留。当前是研究原型，未部署线上，不宣称已达到历史 GPT 的 93 分水平。
