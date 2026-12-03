# GPT-5.5 蒸馏 SFT 数据构造 Pipeline

## 背景与动机

直接用爬取的澎湃原文作为 SFT output 存在一个根本问题：**原文包含大量草稿中没有的信息**（记者采访、背景延伸、额外数据）。模型在 SFT 之后学会了"参考原文扩写"的行为，而非"只依赖草稿生成"，导致 D2（事实准确）大幅下降，unsupported_claims 从 261 处暴增到 515 处。

解决方案：**以 GPT-5.5 为教师**，让它在只看草稿（不看原文）的条件下生成社论，再用 judger 过滤出与 ground truth 原文高度对齐的高质量样本，以此构造干净的蒸馏 SFT 数据。

---

## Pipeline 总览

```
pengpai_shelun_with_draft.jsonl (1200条)
        │
        ▼
  [排除 benchmark 100 条]
        │
        ▼
   训练候选池 (1100条)
        │
        ▼
 ┌──────────────────────────────┐
 │  Step 1: GPT-5.5 生成社论    │  → distill_generations.jsonl
 │  (只看 instruction + draft)  │
 └──────────────────────────────┘
        │
        ▼
 ┌──────────────────────────────┐
 │  Step 2: Judger 双维评估     │  → distill_judgments.jsonl
 │  A. 与 ground truth 相似度   │
 │  B. 内容质量（D1/D2/D4/D6）  │
 └──────────────────────────────┘
        │
        ▼
 ┌──────────────────────────────┐
 │  Step 3: 过滤 & 构造 SFT 集  │  → pengpai_distill_sft.json
 │  similarity ≥ 阈值           │
 │  AND 质量维度全部达标         │
 └──────────────────────────────┘
```

---

## Step 1：GPT-5.5 生成社论

### 目标

让 GPT-5.5 扮演"严格受草稿约束的社论编辑"，只能使用草稿中的事实，输出与 benchmark 生成脚本格式一致的 jsonl。

### Prompt 设计

与 benchmark 完全一致的 instruction（保证训练/评测对齐）：

```
你是澎湃新闻社论编辑。请严格依据下面的无风格结构化写作草稿，
在不遗漏、不虚构关键事实的前提下，写成一篇结构完整、论证清晰、
语气克制且具有澎湃社论风格的文章；只输出标题和正文。

【无风格结构化写作草稿】
{draft_json}
```

**关键约束**：不传入 `reference_output`（原文），模型只能看草稿。

### 实现脚本

`benchmark/build_distill_step1_generate.py`

- 输入：`pengpai_shelun_with_draft.jsonl`，排除 benchmark 100 条
- 并发：8 workers，支持断点续跑（已有 contId 跳过）
- 输出格式（每行一条）：

```json
{
  "contId": "...",
  "topic": "...",
  "draft": {...},
  "ground_truth": {
    "title": "【社论】...",
    "content": "..."
  },
  "gpt55_output": {
    "title": "...",
    "article": "...",
    "raw_output": "..."
  },
  "inference": {
    "model": "gpt-5.5",
    "generated_at": "...",
    "usage": {...}
  }
}
```

---

## Step 2：Judger 双维评估

每条 GPT-5.5 生成结果，用独立 judge prompt 评估两个维度：

### 维度 A：与 Ground Truth 的相似度（SIM）

**评估目标**：GPT-5.5 生成的社论与澎湃原文的**论点对齐程度**——不是字面相似，而是核心判断、论证路径、建议方向是否一致。

**评分标准（0–5 整数）**：

| 分 | 含义 |
|:--:|------|
| 5 | 核心判断、主要论点顺序、建议方向与原文高度一致；可以有不同措辞和例证 |
| 4 | 主要论点对齐，仅有 1 处次要论点缺失或顺序差异 |
| 3 | 核心判断相同但论证路径差异明显，或建议方向部分偏离 |
| 2 | 议题相同但论点方向有实质分歧，或原文的关键转折/深化完全缺失 |
| 1 | 仅有话题表面相关，内容独立发挥 |
| 0 | 与原文议题或立场完全相反 |

> **说明**：此维度不要求字面复现，高分意味着"从相同草稿出发，两位编辑产生了相似的判断和路径"，这正是蒸馏数据有价值的前提。

### 维度 B：生成质量关键维度（QUAL）

复用 benchmark rubric 中权重最高的 4 个维度，快速评估生成质量是否达标：

| 维度 | 含义 | 达标线 |
|------|------|:------:|
| D1 内容覆盖 | 草稿各节核心事实是否完整保留 | ≥ 4 |
| D2 事实准确 | 有无幻觉/未授权事实 | ≥ 3 |
| D4 篇章结构 | 社论层次是否清晰 | ≥ 3 |
| D6 澎湃语体 | 是否符合澎湃新闻评论语感 | ≥ 3 |

judge 返回 JSON：

```json
{
  "sim_score": 4,
  "sim_evidence": "生成文与原文均将'法律约束力不足'作为核心问题，建议方向一致",
  "D1": 5, "D1_evidence": "...",
  "D2": 4, "D2_evidence": "...",
  "D4": 4, "D4_evidence": "...",
  "D6": 3, "D6_evidence": "..."
}
```

### 实现脚本

`benchmark/build_distill_step2_judge.py`

- 输入：`distill_generations.jsonl`
- 并发：8 workers，支持断点续跑
- 输出：`distill_judgments.jsonl`，每条附加 `judgment` 字段

---

## Step 3：过滤 & 构造 SFT 数据集

### 过滤规则

同时满足以下条件的样本才进入最终 SFT 集：

```
sim_score  ≥ 4      # 与原文论证路径高度对齐
D1         ≥ 4      # 内容覆盖完整
D2         ≥ 3      # 无明显幻觉
D4         ≥ 3      # 结构合格
D6         ≥ 3      # 语体符合
正文字数    ≥ 600    # 篇幅基本达标
```

### SFT 样本格式

与 LlamaFactory alpaca 格式完全兼容，**output 替换为 GPT-5.5 生成的文章**：

```json
{
  "instruction": "你是澎湃新闻社论编辑。请严格依据下面的无风格结构化写作草稿，在不遗漏、不虚构关键事实的前提下，写成一篇结构完整、论证清晰、语气克制且具有澎湃社论风格的文章；只输出标题和正文。",
  "input": "【无风格结构化写作草稿】\n{draft_json}",
  "output": "{gpt55_title}\n{gpt55_article}"
}
```

**为什么用 GPT-5.5 输出而非原文**：
- 原文由记者撰写，包含草稿之外的采访信息 → 训练时模型被迫幻觉
- GPT-5.5 只看草稿生成 → output 和 input 信息对齐，模型学到的是"如何从草稿写社论"而非"如何脑补原文"
- sim_score ≥ 4 确保 GPT-5.5 的判断方向与澎湃编辑一致，不是随意发挥

### 实现脚本

`benchmark/build_distill_step3_filter.py`

- 输入：`distill_generations.jsonl` + `distill_judgments.jsonl`
- 输出：`pengpai_distill_sft.json`（alpaca 格式）
- 同时输出 `distill_filter_stats.json`（过滤率统计）

---

## 预期数据规模估算

基于 benchmark 上 GPT-5.5 的表现（D1=5.00, D2=3.83, D6=4.23）以及 sim_score 的预期分布，粗估过滤率约 40–60%：

| 候选 | 预期通过率 | 预期 SFT 样本量 |
|:----:|:---------:|:--------------:|
| 1100 条 | ~50% | ~550 条 |

若最终样本量不足 500 条，可将 sim_score 阈值降至 3，或放宽 D6 至 ≥ 2，再人工抽样复核。

---

## 文件目录规划

```
report_gen/
├── pengpai_shelun/
│   └── pengpai_shelun_with_draft.jsonl      # 原始数据
├── distill/
│   ├── distill_generations.jsonl            # Step1 输出
│   ├── distill_judgments.jsonl              # Step2 输出
│   ├── distill_filter_stats.json            # Step3 统计
│   └── pengpai_distill_sft.json             # 最终 SFT 集
└── benchmark/
    └── build_distill_step{1,2,3}_*.py       # 三个脚本
```

---

## 与当前 SFT 方案对比

| 对比项 | 原方案（原文 output） | 本方案（蒸馏 output） |
|--------|:--------------------:|:--------------------:|
| output 信息来源 | 记者原文（含草稿外事实） | GPT-5.5（只看草稿） |
| D2 幻觉风险 | 高（模型学会脑补） | 低（input/output 对齐） |
| 风格对齐 | 澎湃真实风格 | GPT-5.5 模拟澎湃风格 |
| 数据质量控制 | 无过滤 | sim + 四维质量双重过滤 |
| 预期样本量 | 1100 条 | ~550 条（过滤后） |
| 主要风险 | 幻觉加剧 | GPT-5.5 语体与澎湃有差距 |

---

## 后续实验建议

1. **消融实验**：分别跑「原文 output」「蒸馏 output（sim≥4）」「蒸馏 output（sim≥3）」三个版本，在 benchmark 上对比 D2 和 D6
2. **混合策略**：蒸馏样本（~550条）+ benchmark 100 条 reference 原文 → 兼顾事实约束和真实语体
3. **iterative distillation**：用微调后的模型替换 GPT-5.5 重新生成，再过滤，循环提升
