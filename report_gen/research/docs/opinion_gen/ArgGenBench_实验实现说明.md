# 生产实现到实验 A 的对应关系

本实现是流程的英文原始任务适配，并非逐行复制生产系统，也不是生产证据流程的严格复现。

|生产模块|实验实现|明确差异|
|---|---|---|
|roles.py|core.ROLES|固定全部五角色；保留学科侧重；不动态选角、不添加主题记忆|
|debate.propose_claims|Pipeline roles|每角色一条英文贡献，所有角色独立生成；生产为每角色2–3条中文 JSON 且后续角色看到已有标题|
|debate._challenge|challenge_0/1|反方与政策审查者分别读全部候选，保留原任务|
|debate._revise|revision_0/1|协调员逐观点修订，始终附原始任务及两方挑战；保存完整文本|
|fact_judge|dual_judges|支持/质疑裁判互不见结果；证据维改为任务贡献维，另保留推理维；每维零和10分，两裁判四项支持分/40|
|payoff|select|沿用0.55通过、0.40条件、低于0.40淘汰；条件最多2条；每角色只有一条，保留所有通过角色；按双裁判总分排序，移除不存在的证据覆盖、自评信心、中文社论张力加成|
|payoff 去重|similarity|中文字符 bigram 改为英文词 bigram Jaccard，阈值0.45|
|rhetoric/workflow|integrate|统一英文整合模板，仅读取入选终稿；不接中文六段社论、检索、LoRA或旧聚类摘要|

B0 原题直接生成；B1 单 agent 多轮自查修订（开发集校准预算）；B2 五角色独立生成直接整合；Ours 完整适配流程。消融 `no_debate`、`no_judge`、`no_selection` 已实现，未跑之前不得标为已验证。全部调用使用同一模型权重、原生 chat template、BF16，top_k20、repetition_penalty1.05；随机 seed 由试验 seed、题目、方法、阶段确定。模型批处理会使各阶段随机数消费不同，不声称与串行生成逐 token 一致。

无可信证据时不伪造 evidence_ids。实验 B、角色完整答案对照、独立人工复核和三次重复需分别运行并报告，不能由本次最终文章分数代替。

## 计分与失败

词数使用 Unicode word token，内部撇号和连字符视为同词；独立标点不计数。此规则并未证实与原论文 LF 实现完全一致。ROUGE-L 使用 lowercase alphanumeric token、无 stemming 的 LCS F1（对应 rouge_score 默认 tokenizer）；不是衡量观点质量的主指标。

IF/Quality 每题四项判断（两维×两顺序）；严格检测未知、重复、非法与缺失判断。当前助手只可标为隐藏方法名的 GPT-6 模型评测，不是独立盲评；不编造模型 API 标识。缺少全部外评时不出总体胜率结论。空输出/解析错误保存失败记录，统计保留在分母，不自动选择更好的重试。系统异常后可从逐阶段 trace 恢复，签名不一致则拒绝恢复。

## 可复核版本

每次运行保存 manifest、所有 runner 源码快照、配置、测试/开发数据 hash、运行环境、ID、原始逐调用 prompt/response、token 与耗时。推理耗时按同批平均分摊，批次延迟不是每个请求的独占延迟。prompt/completion 均实际计数，最终稿和内部调用可通过 stage 区分。正式全量是否运行及实际评分覆盖以日志与 summary 为准。

最终候选 v4 的共同长度提示还进入 system message；原任务的显式格式要求优先于建议的段落结构。这是所有组相同的任务适配。B1 校准到5轮自查修订。批次调度最多8个任务、每批最多10个请求；响应记录实际批次 seed、大小和完整 system prompt。线程仅负责独立任务编排，GPU 推理由单个调度器执行，无外部模型或子代理参与生成。
