# Hyperagents 调研与本地适配

日期：2026-10-17。本文区分论文结论、实现事实与待验证假说；实验结果另见 `experiment_log.md`。

## 阅读与代码证据

- 论文：[Hyperagents, arXiv:2603.19461v1](https://arxiv.org/html/2603.19461v1)。已下载正文至 `research/hyperagents_paper.html`，文本副本为同目录 `.txt`。
- 官方仓库：[facebookresearch/HyperAgents](https://github.com/facebookresearch/HyperAgents)，已 clone 至 `vendor/HyperAgents`。
- 固定 commit：`59a68f672dfb92c74aeb7e61535d776fb36e172d`。使用浅克隆，未安装其全部领域依赖或运行完整 DGM-H 实验。
- 来源摘要及论文哈希：`research/source_manifest.json`。
- 上游仓库许可证为 CC-BY-NC-SA-4.0。这里的领域 harness 独立实现，未直接复制其运行器；后续使用上游代码仍须遵循其许可。

## 核心机制

普通反思/提示优化只改变 task agent；Hyperagent 将 task 与负责产生修改的 meta agent 一起纳入可变程序。父代 meta 产生 `(task_child, meta_child)`；下一次产生候选时必须真正使用 `meta_child`，否则只是存了一段未生效的“自改进提示”。

官方 `meta_agent.py` 的初始指令只要求修改代码库，工具调用和运行器提供修改能力。`generate_loop.py` 负责在隔离容器中运行父代、收集差异、调度评测及维护档案。`utils/gl_utils.py::select_parent` 支持 best/latest/random/score_prop/score_child_prop；不要把 `select_next_parent.py` 中的随机选择误认作所有运行的默认方法。

论文 A.2 描述 sigmoid 分数权重乘 `1/(1+n_children)`；本次固定 commit 的 `score_child_prop` 实际使用 `exp(-(children/8)^3)`。论文与代码的具体选择权重存在差异，正式复现必须说明采用哪一个。

档案保留旧分支与失败信息，防止只能沿最近一步向前。主论文固定外层选择和评测；并不是所有组成部分都无限制地自修改。

`imp@k` 比较在 k 次提案预算内、根据验证集挑选的候选相对起始任务代理的独立测试增益。它需要冻结被测 meta；不能把连续演化的最佳开发集分数直接当作此指标。论文中迁移起点继续演化得到 0.640、原始起点 0.610，差异未显著；不能据此承诺持续自加速。

## 对本任务的适配

历史 LoRA v2 100 题均分 87.70，GPT-5.5 输出历史均分 93.00；本次本地重新读取并验证均值。优先解决 D2（无依据事实）、D1（覆盖）和 D5（论证），保留 LoRA 已有篇章及语体。

本次最小实现是**配置级 Hyperagent**：

1. 固定 LoRA v2 权重、输入草稿与历史输出，消除重新采样混杂。
2. Qwen2.5-72B 给出定位到原句 SHA256 的局部修改。补丁必须指向草稿 section；禁止新数字，限制修改比例与次数；未通过验证时回退。
3. 固定复核器检查新事实、遗漏及退化，不让 meta 改写复核规则。
4. meta 根据开发集反馈改写 task 的审查指令、修改预算、轮数，以及 meta 自身的下一代改进指令与反馈样本数。
5. hyper 与 fixed-meta 两个分支均从相同起点出发，各提两次候选。两代沿 latest-parent 链执行，以确保第二代真实使用第一代改过的 meta。档案保留全部候选，最终从各分支档案选最佳，而不是必须选择末代。
6. 开发集选每条分支候选，验证集在候选间冻结最终策略，最后才读取内部 holdout 评分。

这实现了有限策略空间内的 meta 自修改，不等同于论文的任意 Python 代码自修改，也不等同于训练 LoRA 权重。小规模两代实验无法单独证明“改进能力变强”；仍需要重复种子、迁移及按实际 token 的预算对齐实验。

## 评测边界与成本归因

生成/诊断/meta 从不接收 reference_output。原文仅由外部评分器使用。草稿清单直接保存各节原始 span，不用强模型重新提取成潜在失真的“真值”。

Qwen72B 的 replacement 是新生成的句子，必须将系统标为 **LoRA v2 + 外部局部编辑**，不能称为纯 LoRA 提升。固定修订对照用于分离“强模型辅助”与“搜索”收益；fixed-meta 对照用于初步区分 meta 自修改收益。

用户已要求不调用历史内部评测域名。后续 API 层只允许 SiliconFlow 主机，凭据从原项目既有 config 在内存中加载，或使用 RSI_API_KEY，不保存密钥。历史 GPT 输出仅作静态数据。

新的裁判得分不能直接与历史 87.70/93.00 相减。必须让同一新裁判、同一 prompt、同一题目重评 LoRA 与历史 GPT 输出，并报告成对差值、九维变化及诊断；若裁判出现天花板，要先报告校准失败。

100 题已经参与历史模型比较。本次划分只能称内部 holdout，不能称从未使用的最终测试集。所有新推理、评测和失败产物仅写当前研究目录，不改线上服务、训练权重和原 benchmark。
