# xzy_ReportGenerate：Agentic Plan–Write 工作流审计报告

> 审计对象：远程目录 `/home/admin2024/repos/xzy_ReportGenerate`  
> 审计方式：只读检查主入口、Agentic 论证模块、Plan–Write 模块、提示词、运行产物及一个真实案例  
> 案例主题：`新加坡人工智能行业发展与前景`，输出类型：`shelun`

## 一、结论摘要

这个项目已经不是简单的“检索—聚类—一次性生成”，而是一条相对完整的 Agentic 报告流水线：

1. 改写检索词；
2. 从全文和段落索引检索材料；
3. 对段落进行 DBSCAN 聚类；
4. 多角色提出论点；
5. 两轮质疑与修订；
6. 双视角事实裁判；
7. 基于收益函数筛选论点；
8. 生成编辑计划；
9. 并行撰写各节；
10. 合并、统一文风并自评；
11. 保存正文、论证记录和评测指标。

整体设计的长处是把“检索、观点竞争、事实审查、篇章规划、正文写作”拆成了可观察的阶段。当前最大的结构性问题则是：**事实控制在进入 writing 层时发生了信息损失**。事实裁判验证的是结构化 claim，但 PlanWriteAgent 实际收到的主要是簇摘要和少量原始段落；claim 的证据 ID、裁判结论和 payoff 分数没有形成写作时的强约束。因此，上游通过事实审查，并不等于最终文章中的每个事实都通过审查。

此外，代码中同时存在“联合早报社论”和“澎湃新闻社论”两套目标文风，标题格式、段落数量和段落长度规则也互相冲突。真实案例最终服从了后加载的澎湃提示词，说明 merge 阶段对前序规划具有较强覆盖作用。

## 二、系统总流程

```mermaid
flowchart TD
    A["用户输入 query / size / 聚类参数 / style"] --> B["LLM 改写为 5–12 个检索查询"]
    B --> C["Elasticsearch 全文检索 + 段落语义检索"]
    C --> D["按 content_id 去重"]
    D --> E["BGE 中文向量化"]
    E --> F["DBSCAN 余弦聚类"]
    F --> G["每簇选中心附近代表样本"]
    G --> H["动态选择专家角色"]
    H --> I["专家提出结构化 claims"]
    I --> J["对抗批评者 + 政策可行性审查"]
    J --> K["两轮 challenge / revise"]
    K --> L["支持型与怀疑型双裁判"]
    L --> M["事实门控 + payoff 排序 + 去重"]
    M --> N["EditorialRhetoricPlanner 生成 editorial_plan"]
    N --> O["PlanWriteAgent 并行写各 section"]
    O --> P["合并 section drafts + 加载 style prompt"]
    P --> Q["Reviewer 润色并返回质量 JSON"]
    Q --> R["保存报告、agentic JSON、arguments、metrics、LLM judge"]
```

主入口位于 `tweet_clustering_report_clean.py`；Plan–Write 的主体在 `modules/plan_write_agent.py`；Agentic 编排在 `modules/agentic_report/workflow.py`。

## 三、检索与聚类阶段

### 3.1 用户输入

命令行入口接收的核心参数包括：

- `query`：用户主题；
- `size`：检索规模；
- `eps`、`min_samples`：DBSCAN 参数；
- `style`：`shelun` 或 `gongwen`。

### 3.2 查询改写

`rewrite_query` 使用 LLM 把原始主题扩展为约 5–12 条检索表达，并要求保留原始 query。目的不是改写写作任务，而是提高搜索召回率。

### 3.3 两路检索

系统同时检索：

- 文章级结果：用于获得较完整的文章上下文；
- 段落级结果：从 `zaobao_paragraphs_new` 中进行向量语义检索，使用 BGE 中文 embedding 和 cosine script score。

检索结果随后按 `content_id` 去重。当前 Agentic v2 虽然接收了全文结果，但角色上下文构造实际上主要使用去重后的段落集合；不同角色也共享同一批材料，并未发生真正的“角色专属二次检索”。

### 3.4 DBSCAN 聚类

去重段落再次向量化，然后使用余弦距离 DBSCAN 聚类。每个簇会选择接近簇中心的若干代表段落。不过进入 Agentic 论证时，代码实际按簇取前若干段落，未完全沿用“最靠近中心”的代表样本排序。这会造成“展示出来的代表样本”和“专家实际阅读的证据”不完全一致。

## 四、Agentic 论证阶段

### 4.1 角色体系

系统定义了五类专家骨架：

- 区域国别专家；
- 政治与治理专家；
- 经济与产业专家；
- 安全与地缘政治专家；
- 社会与文化专家。

另有两个挑战角色：

- 对抗性批评者；
- 政策可行性审查者。

系统先根据主题为固定专家骨架生成 topic persona，再根据证据密度、议题属性和观点互补性选择参与角色。这里的“动态”主要体现为角色选择与主题先验变化，而不是动态创造无限角色。

### 4.2 专家提出 claim

每名入选专家针对每个簇提出约 2–3 个结构化论点。核心字段为：

```json
{
  "title": "论点标题",
  "explanation": "50–150 字的解释",
  "evidence_ids": ["证据段落 ID"],
  "stance": "supportive | cautious | critical",
  "confidence": 0.0
}
```

提出论点后，代码会检查 claim 中的数字是否在证据上下文中出现，并尝试删除无来源数字所在的片段。这是一个有价值的硬约束，但它只覆盖初始 proposal；后面的修订、簇摘要、分段写作、合并和润色没有重新应用同一数字约束。

### 4.3 两轮挑战与修订

对抗性批评者从证据不足、因果跳跃、单一视角等方向提出质疑；政策可行性角色侧重执行主体、成本、条件和副作用。协调器据此修订 claim 的解释与置信度。当前案例中，8 个受质疑论点均发生了修订，修订覆盖率为 1.0。

### 4.4 双视角事实裁判

每个 claim 由同一底层 LLM 以两套不同提示分别扮演：

- 支持型裁判；
- 怀疑型裁判。

每次从 evidence 和 reasoning 两方面评分，总和约束为 10；综合支持强度为：

`S = (Sa + Sb) / 20`

门控规则为：

- `S ≥ 0.55`：通过；
- `0.40 ≤ S < 0.55`：有条件通过；
- `S < 0.40`：拒绝。

裁判还可以生成 `revised_text`。需要注意，两名裁判并非两个独立模型，所以该设计能增加审视角度，但不能等同于模型独立性。解析失败时的默认分数会落在中间区间，可能让异常样本进入 conditional rescue。

### 4.5 payoff 筛选

每簇最多保留 4 个论点。综合分大致由以下部分组成：

| 项目 | 权重 |
|---|---:|
| 事实裁判得分 | 35% |
| 证据覆盖 | 20% |
| LLM 自报置信度 | 15% |
| 区域相关性 | 15% |
| 编辑张力 | 15% |

随后使用中文字符 bigram Jaccard 去重，阈值约 0.45，并照顾角色多样性。通过门控的 claim 优先；条件通过的 claim 在带有 revised text 时可能被救回。最后跨簇再次去重并选择全局前 12 个观点。

### 4.6 生成簇摘要和编辑计划

系统为每簇生成约 250–400 字摘要，再由 `EditorialRhetoricPlanner` 生成适配 PlanWriteAgent 的 `editorial_plan`。一个重要实现细节是：Planner 函数虽然接收了 `all_claims` 和 `payoff_scores`，但当前提示构造主要使用簇摘要，并没有把完整 claim、证据 ID 和 payoff 数值写入规划提示。这导致计划阶段再次丢失上游筛选信息。

## 五、Writing 部分的真实输入契约

### 5.1 PlanWriteAgent 顶层输入

Writing 的核心调用可以抽象为：

```python
PlanWriteAgent.generate(
    query=query,
    selected_clusters=selected_clusters,
    report_style=report_style,
    editorial_plan=editorial_plan,
)
```

四项输入的职责是：

| 输入 | 作用 |
|---|---|
| `query` | 写作主题和全篇相关性锚点 |
| `selected_clusters` | 写作事实材料，主要包括簇摘要和原始证据段落 |
| `report_style` | 选择社论或公文提示词 |
| `editorial_plan` | 标题、总论点、章节目标、关键点和章节—证据簇映射 |

### 5.2 `editorial_plan` 的形式

实际结构可表示为：

```json
{
  "title_hint": "建议标题",
  "global_thesis": "全文总论点",
  "sections": [
    {
      "section_name": "章节名",
      "section_goal": "本节在论证链中的职责",
      "key_points": ["必须覆盖的观点 1", "必须覆盖的观点 2"],
      "related_cluster_ids": ["cluster_0"]
    }
  ]
}
```

如果没有传入 `editorial_plan`，PlanWriteAgent 会自行构造一个计划；正常 Agentic v2 流程会优先使用 RhetoricPlanner 生成的计划。

### 5.3 `selected_clusters` 的形式

当前 writing 层实际依赖的最小结构接近：

```json
[
  {
    "cluster_id": "cluster_0",
    "summary": "该证据簇的综合摘要",
    "paragraphs": [
      {
        "paragraph_id": "p_xxx",
        "content": "原始材料段落",
        "title": "来源标题",
        "source": "来源信息"
      }
    ]
  }
]
```

兼容代码也会读取 `structured_summary`、`theme` 等字段。写作阶段通常只向每节提示中放入每簇至多 4 个段落，每段截断到约 280 字；最终合并和 reviewer 的证据摘要更少，通常是每簇前 2 段。

**当前缺失字段：**最终通过的 claim、claim 对应的 evidence IDs、FactJudge verdict、support strength、payoff score、允许使用的数字与专名清单。这正是事实约束在 writing 入口被削弱的位置。

### 5.4 单节 writer 实际看到什么

每一个 section 被格式化成一段自然语言提示，逻辑上类似：

```text
主题：新加坡人工智能行业发展与前景
文体：shelun
当前位置：第 3 节 / 共 6 节

章节名称：人才与技术
章节目标：分析人工智能人才规模、技术应用与产业能力之间的关系
关键点：
- 本地人才储备不足
- 技术应用需要从计划走向产业落地

可用证据：
[cluster_0]
簇摘要：……
证据 1：全国人工智能策略 2.0 计划把本地 AI 从业员队伍增加三倍……
证据 2：AI.SG 五年投入……
……

输出要求：
- 只输出本节 Markdown；
- 以“## 人才与技术”开头；
- 不脱离证据；
- 与全篇位置相适应；
- 采用指定社论语体。
```

各节使用最多 4 个线程并行生成，生成顺序在汇总时恢复。并行提高了速度，但不同 section 看不到相邻 section 的真实文本，只知道自己的位置和计划，因此容易重复引言、重复数字、重复总结或出现语气漂移。

### 5.5 merge 阶段输入

所有 section drafts 直接拼接，另附每簇少量证据和完整 style prompt，再交给“资深编辑”执行：

- 消除重复；
- 合并断裂段落；
- 统一标题和文风；
- 保持事实与主题一致；
- 输出一篇完整报告。

该阶段温度约 0.3。因为它拥有重写整篇文章的权限，而且加载了完整风格提示，所以最终文本可能明显偏离 section writer 的标题格式、段落规则甚至局部事实措辞。

### 5.6 reviewer 阶段输入与输出

Reviewer 接收：

- query；
- report_style；
- 精简证据摘要；
- merge 后全文。

它被要求返回严格 JSON：

```json
{
  "refined_text": "润色后的完整正文",
  "quality": {
    "coverage": "覆盖评价",
    "structure": "结构评价",
    "relevance": "相关性评价",
    "faithfulness": "事实忠实度评价",
    "notes": "其他说明"
  }
}
```

如果 JSON 解析失败，代码会静默回退到 merge 文本，并返回空质量信息。Reviewer 与 writer/merge 依赖同一类生成模型，而且只看到压缩证据，因此这一步属于自评与润色，不是严格的最终事实验证。

## 六、真实 Case：新加坡人工智能行业发展与前景

### 6.1 编辑计划

真实运行生成的计划为：

- 标题建议：`社论：新加坡AI产业的机遇与挑战`；
- 总论点：政府支持为 AI 产业创造机会，但人才不足和全球经济波动构成约束；
- 六个计划章节：
  1. 引言；
  2. 政府支持与政策；
  3. 人才与技术；
  4. 挑战与风险；
  5. 应对策略；
  6. 展望未来。

六节全部指向 `cluster_0`。这表明该次检索和聚类最终只形成了一个有效证据簇，因此章节差异主要来自 planner 对同一簇的功能性拆分，而不是多簇之间的观点整合。

### 6.2 Writing 可见的主要证据

案例材料主要包括：

- 全国人工智能策略 2.0 提出扩大本地 AI 人才队伍；
- AI.SG 的投入、覆盖领域和产业推动；
- 制造业在经济中的重要性及其受全球波动影响；
- 医疗、交通等应用方向；
- 人才依赖和技术落地之间的张力。

最终保留 4 个 claims，来自 2 类专家，其中区域专家 3 个、经济专家 1 个；立场分布为谨慎 2 个、支持 2 个。FactJudge 对论点的平均支持强度约为 0.52，8 次裁判结果中通过 5、有条件通过 2、拒绝 1。

### 6.3 最终文章表现

最终标题变成：

`【社论】新加坡AI雄心：人才与挑战并存`

正文形成约 7 个自然段，基本遵循“政策进展—人才约束—产业应用—风险—建议—展望”的路径。优点是议题集中、立场相对克制，也确实把“机会与约束”写成了贯穿线。

但案例也非常清楚地显示了当前链路的四个问题：

1. **标题格式被 merge 提示覆盖。** Planner 和 PlanWrite 的规则偏向 `社论：……`，最终却服从澎湃提示中的 `【社论】……`。
2. **同一关键数字发生重复。** 并行 section 在不知道邻节正文的情况下各自调用相同证据，merge 未完全消除重复。
3. **出现上游 claim 中没有被结构化授权的细节。** 例如某些奖学金、实习、初创企业扶持等建议性细节，未必能直接追溯到本次传入的证据段落。它们可能是合理建议，但在“结构化草稿是唯一事实来源”的严格任务中仍应被标注为建议，而不能写成既有事实。
4. **最终数字审查仍发现异常。** LLM judge 的 grounding 结果为 supported 13、unsupported 1、unsure 2，支持率约 81.25%。这证明 proposal 阶段的数字过滤无法保护最终稿。

运行指标还显示，保存文件统计为 3817 字、33 段、5 个 section，而真正社论正文约 7 段。这说明评测很可能把正文后的证据附录或过程信息也纳入了部分文本指标，导致长度、段落、自相似度和文风指标受到污染。正文和附录应拆开评测。

## 七、两套文风规则的直接冲突

当前代码存在明显的目标语体冲突：

| 位置 | 目标或规则 |
|---|---|
| `PlanWriteAgent._shelun_style_guide` | 联合早报社论 |
| section writer 规则 | 联合早报式社论写法 |
| RhetoricPlanner | 联合早报社论规划 |
| `prompts/shelun_report_prompt.txt` | 澎湃新闻社论 |
| planner 标题 | `社论：……` |
| merge 风格标题 | `【社论】……` |
| PlanWrite 段落 | 7–10 段，每段约 120–220 字 |
| merge 风格提示 | 8–12 段，多数约 80–180 字，总体约 1000–1400 字 |

由于后加载的 merge prompt 可以重写全文，真实结果更接近后者。对于文风控制器实验，这种冲突会让训练数据、生成提示和评测目标不在同一分布上，必须首先统一。

## 八、关键问题清单

### P0：会直接影响事实正确性或安全性

1. **最终正文没有 claim 级事实门控。** 上游只验证 claim，未验证最终每一句话。
2. **writing 输入丢失证据链。** evidence IDs、verdict、payoff 没有继续传递。
3. **正文与附录疑似混评。** 会让自动指标失真。
4. **代码和运行脚本存在硬编码密钥。** 应立即撤销并轮换相关凭据，改用环境变量或密钥管理服务；本报告不记录具体密钥。

### P1：会显著影响文风和稳定性

1. “联合早报”与“澎湃”提示冲突；
2. 标题、段落数、段落长度冲突；
3. section 并行写作缺少共享事实台账和相邻上下文；
4. merge 权限过大，能引入新事实并覆盖 planner；
5. reviewer 是生成模型自评，不是独立 verifier；
6. planner 接收参数但未真正使用完整 claims/payoff。

### P2：工程可维护性问题

1. README 仍描述较早的三步流程，与当前 Agentic v2 不一致；
2. `review_arguements` 目录名存在拼写问题；
3. `writing_meta` 虽在运行时构造，但没有作为独立、稳定的中间产物完整保存；
4. shell 脚本使用 `eval` 拼接命令，若 query 来自外部输入会带来命令注入风险；
5. 代表段落与 Agent 实际消费段落的选择逻辑不完全统一。

## 九、建议的 Writing v2 输入形式

建议不要让 writing 直接消费“摘要 + 松散段落”，而改为消费一个不可越权的 `WritingPacket`：

```json
{
  "task": {
    "query": "新加坡人工智能行业发展与前景",
    "target_style": "pengpai_editorial",
    "length_range": [900, 1300]
  },
  "editorial_plan": {
    "title_hint": "……",
    "global_thesis": "……",
    "sections": []
  },
  "approved_claims": [
    {
      "claim_id": "c01",
      "canonical_text": "……",
      "stance": "cautious",
      "evidence_ids": ["e03", "e07"],
      "fact_band": "pass",
      "support_strength": 0.68,
      "payoff_score": 0.74,
      "allowed_inference": "只能表述为可能性，不可写成既成事实"
    }
  ],
  "evidence_ledger": {
    "e03": {
      "text": "……",
      "source": "……",
      "allowed_numbers": ["15000", "三倍"]
    }
  },
  "entity_ledger": {
    "allowed_entities": ["AI.SG", "全国人工智能策略2.0"],
    "aliases": {}
  },
  "prohibitions": [
    "不得新增未经 evidence_ledger 支持的数字、机构、政策、案例",
    "建议性内容必须用应当、可以、需要等规范性表达"
  ]
}
```

每个 section 只获得分配给它的 approved claims 和对应 evidence；merge 只能调整顺序、衔接、重复和句式，禁止新增实体、数字和事实命题。最终再执行一次 sentence-level entailment 检查：把正文拆成原子事实，逐条映射 evidence IDs；未映射句子必须删除、降格为明确判断，或回到检索层补证据。

## 十、建议的改造后流程

```mermaid
flowchart LR
    A["检索证据"] --> B["结构化 claim"]
    B --> C["双裁判 + payoff"]
    C --> D["冻结 ApprovedClaimSet"]
    D --> E["Planner 只使用已批准 claims"]
    E --> F["按 section 分配 claim/evidence"]
    F --> G["并行草拟"]
    G --> H["受限 merge：不得新增事实"]
    H --> I["句子级事实映射"]
    I -->|未通过| J["删除 / 降格判断 / 补检索"]
    J --> I
    I -->|通过| K["独立文风评测"]
    K --> L["只输出正文；附录另存"]
```

推荐按以下顺序改造：

1. 先统一唯一目标文风和标题、长度规范；
2. 定义并落盘 `WritingPacket`；
3. 把 approved claims、evidence IDs、verdict 和 payoff 真正传进 planner/writer；
4. 给 merge 加“只可改写、不可新增事实”的输入输出校验；
5. 在最终稿后增加原子事实—证据映射；
6. 分开保存和评测 `final_text.md`、`evidence_appendix.md`、`writing_trace.json`；
7. 最后再优化角色专属检索、并行写作一致性和更强的独立 judge。

## 十一、总体评价

当前实现已经具备一个研究型 Agentic Report Generator 的基本骨架，尤其是“多角色主张—挑战修订—双视角事实裁判—收益筛选—编辑规划”这一段，远强于直接把检索结果塞给单个模型。但现有系统更像“上游严谨、下游重新自由生成”：越接近最终文本，结构化事实约束反而越弱。

如果目标是训练和评测一个严格的澎湃社论文风控制器，最值得优先做的不是继续增加 Agent 数量，而是建立从 evidence 到 claim、从 claim 到 section、从 section 到 final sentence 的**不可丢失证据链**。这会同时改善事实幻觉、错误归因、评测可信度和后续 SFT/DPO 数据的可用性。
