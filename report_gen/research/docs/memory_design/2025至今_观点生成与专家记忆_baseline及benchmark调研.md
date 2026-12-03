| 观点生成 baseline | 做法 | 比较目的 | 来源 |
|---|---|---|---|
| 单 agent | 一个模型直接生成观点 | 多智能体是否有帮助 | [Creative-MAD 官方实现](https://github.com/DA2I2-SLM/Creative-MAD) |
| 独立生成后筛选 | 多次独立生成，再筛选结果 | 提升是否仅来自更多生成次数 | 同上 |
| 固定角色多 agent | 固定角色，进行普通讨论 | 动态选角、质询和裁判是否有额外价值 | 同上 |
| Creative-MAD（2026） | 固定不同思考方式，选择差异较大的讨论对象 | 与近期维持观点多样性的方法比较 | [论文](https://arxiv.org/abs/2609.00683) · [代码](https://github.com/DA2I2-SLM/Creative-MAD) |

| 观点生成 benchmark | 年份 | 公开数据 | 原评测内容 | 本项目用法 |
|---|---|---|---|---|
| [ArgGenBench](https://github.com/bj-jin/ArgGenBench) | 2026 | 82 个主题、803 条任务；人工核验的参考论点 | 指令遵循、长度遵循、逻辑、说服力、清晰度 | 测论点质量；不能单独证明多视角覆盖更好 |
| [PERSPECTRA](https://github.com/caisa-lab/ICLR-2026-Pespectra) | 2026 | 100 个主题、762 个正反观点、3,810 条扩展论述 | 观点计数、观点匹配、立场判断 | 改造成观点覆盖与重复测试；不是现成的生成评测，讨论文本也不等于核实过的事实证据 |

| 专家记忆 baseline | 年份 | 做法 | 比较价值与优先级 | 来源 |
|---|---|---|---|---|
| 无记忆 | 基础控制组 | 不使用历史反馈 | 必选：确认记忆整体是否有效 | [MemoryBench 实现](https://github.com/THUIR/MemoryBench) |
| 现有记忆 | 项目当前版本 | 使用当前反馈存储、检索和注入流程 | 必选：确认改进是否优于现有实现 | 项目代码 |
| Mem0 | 2025 | 提取重要信息，更新、保存并检索 | 优先：与通用记忆方案比较 | [论文](https://arxiv.org/abs/2504.19413) · [MemoryBench 集成实现](https://github.com/THUIR/MemoryBench) |
| A-MEM | 2025 | 将记忆整理为带关键词、标签和关联的笔记，并更新旧记忆 | 扩展：比较记忆组织方式 | [论文](https://arxiv.org/abs/2502.12110) · [MemoryBench 集成实现](https://github.com/THUIR/MemoryBench) |
| AdaMem | 2026 | 根据反馈调整“什么值得记住”的规则 | 优先扩展：比较反馈驱动的记忆优化；重点是写入选择 | [论文](https://arxiv.org/abs/2606.21144) · [代码](https://github.com/galaxyChen/AdaMem) |

| 专家记忆 benchmark | 年份 | 原评测内容 | 本项目用法 | 公开资源 |
|---|---|---|---|---|
| MemoryBench | 2025 | 从用户反馈积累经验；支持固定反馈回放和实时交互 | 优先借用实验框架，选择写作子集 | [代码](https://github.com/THUIR/MemoryBench) · [数据](https://huggingface.co/datasets/THUIR/MemoryBench) |
| PrefEval | 2025 | 3,000 组偏好与问题、20 个主题；测试多轮对话后的偏好遵循 | 测“以前提过的要求，下次是否遵守”；不直接覆盖专家纠错 | [论文](https://arxiv.org/abs/2502.09597) · [代码与数据](https://github.com/amazon-science/PrefEval) |
| MemoryAgentBench | 2025 | 检索、新信息学习、长程理解、冲突处理与遗忘 | 选取冲突更新相关子任务，不必全量跑 | [代码](https://github.com/HUST-AI-HYZ/MemoryAgentBench) · [数据](https://huggingface.co/datasets/ai-hyz/MemoryAgentBench) |
| AdaMem-Bench | 2026 | 五个十周合成故事，测试反馈后的记忆选择、检索和问答 | 测记忆准确性和噪声过滤；不能代替写作建议遵循测试 | [代码与数据](https://github.com/galaxyChen/AdaMem) |

| 建议实验组合 | baseline | 公开测试 | 自建测试与指标 |
|---|---|---|---|
| 观点生成 | 单 agent、独立生成后筛选、固定角色多 agent、Creative-MAD、完整方法 | ArgGenBench；改造后的 PERSPECTRA | 相同新闻材料：观点覆盖、重复程度、证据支撑、论点质量 |
| 观点生成消融 | 完整方法；分别去掉动态选角、质询、双裁判 | 与主实验使用相同测试题 | 比较各模块对质量、覆盖和成本的贡献 |
| 专家记忆 | 无记忆、现有记忆、Mem0、改进记忆；后续加 AdaMem | MemoryBench 写作子集；PrefEval | 专家反馈后换材料：旧错复发率、建议遵循率、无关建议误用率 |
| 记忆更新与边界 | 使用同一批记忆方法 | MemoryAgentBench 相关子任务，可选 | 包含该用建议、不该用建议、专家修改旧建议三类任务 |

| 范围与实验约定 | 说明 |
|---|---|
| 调研时间 | 2026-11-23；研究与 benchmark 范围为 2025 年至今 |
| 基础控制组年份 | 单 agent、无记忆等是必要控制组，不算近期新算法；上表列出近期公开框架中的实现 |
| Debate-to-Write | COLING 2025，但预印本首次发布于 2024 年；未列入主推荐。[年份来源](https://github.com/Derekkk/LLM4ArgGen) |
| 新框架与旧语料 | MemoryBench、MemoryAgentBench 于 2025 年发布，但含较早语料；若原始语料也限定年份，优先选 MemoryBench 中基于 [WritingBench（2025）](https://arxiv.org/abs/2503.05244) 的子集 |
| 公平比较 | 使用相同底座模型、输入材料和输出数量；报告 token 成本，增加相近计算预算的对照 |
| 评测独立性 | 测试答案不提前写入记忆；生成流程内的裁判不能作为唯一评测依据，补充独立评分与人工抽查 |
| 改造数据 | 翻译或改变任务后标为“改造版”，与原榜单分开报告；PERSPECTRA 未收录的新观点不直接判错 |
