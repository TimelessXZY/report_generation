# 论点分析与专家交互审阅模块

本模块在 **Tweet 聚类完成之后、最终报告生成之前** 插入一层「论点生成 + 专家审阅」阶段。大模型会先为每个聚类提炼**共同主题、论点、解释与证据（含 tweet 编号）**，专家可查看、修改、补充，确认后再交给 `PlanWriteAgent` 撰写社论/公文。

工作流可在本阶段**暂停**；审阅结果以 JSON 持久化，支持稍后恢复继续生成报告。

---

## 目录结构

```
modules/argument_review/
├── README.md           # 本文档
├── __init__.py         # 模块导出
├── models.py           # 数据结构（Viewpoint、ClusterArgumentReview、ReviewSession）
├── analyzer.py         # LLM 论点生成 + 文本解析为结构化对象
├── expert_session.py   # 命令行专家交互审阅
├── formatter.py        # 转为下游报告所需的 clusters 列表
├── session_store.py    # 审阅会话 JSON 读写
├── sanitize.py         # 保存前剔除 embedding 等大字段
└── workflow.py         # 串联：生成 → 审阅 → 输出 clusters
```

审阅会话默认保存在项目根目录：

```
/data/xzy_ReportGenerate/review_sessions/
  └── review_中韩关系_shelun_20260521_143022.json
```

---

## 整体流程

```
用户 query
    ↓
检索 tweets + DBSCAN 聚类
    ↓
┌─────────────────────────────────────┐
│  argument_review 模块（本模块）        │
│  1. ArgumentAnalyzer 生成论点/证据     │
│  2. ExpertReviewSession 展示与编辑     │  ← 可在此暂停（--interactive / --review-only）
│  3. ArgumentFormatter 输出 clusters   │
└─────────────────────────────────────┘
    ↓
PlanWriteAgent 撰写最终报告
    ↓
输出 Markdown 报告
```

---

## 命令行用法（推荐）

所有示例均在项目根目录 `/data/xzy_ReportGenerate` 下执行。

### 前置条件

- Elasticsearch 已启动，且 `tweets_index` 有数据
- 已安装 `requirements.txt` 中的依赖
- 配置好 `--llm_api_key`（或设置 `RG_LLM_API_KEY` 环境变量；本地配置见项目根目录 README）

---

### 模式一：默认（无交互，一键出报告）

不进入专家审阅，LLM 自动生成论点后直接写报告。行为与改造前基本一致。

```bash
python tweet_clustering_report.py \
  --query "中韩关系" \
  --size 200 \
  --report_style shelun \
  --output reports/
```

---

### 模式二：交互审阅后生成报告（推荐用于专家把关）

检索、聚类、论点生成完成后，进入**命令行交互**；输入 `continue` 确认后再生成最终报告。

```bash
python tweet_clustering_report.py \
  --query "中韩关系" \
  --size 200 \
  --report_style shelun \
  --interactive \
  --output reports/
```

**典型操作顺序：**

1. 等待聚类与论点生成完成，出现 `专家审阅>` 提示符  
2. `list` — 查看所有聚类概览  
3. `show cluster_0` — 查看某聚类的主题、论点、证据、代表 tweet  
4. 按需 `theme` / `edit` / `expert` / `add` 修改  
5. `approve` 或 `approve cluster_0` — 标记已审阅  
6. `save`（可选，中途保存）  
7. `continue` — 确认完成，自动保存会话并继续写报告  

若在未输入 `continue` 的情况下退出（`quit` 或 Ctrl+C），**不会**生成最终报告；可使用已保存的 JSON 通过模式四恢复。

---

### 模式三：仅完成论点审阅（不生成最终报告）

适合「今天先审观点，改天再出报告」的分步流程。执行结束后会打印会话文件路径。

```bash
python tweet_clustering_report.py \
  --query "中韩关系" \
  --size 200 \
  --report_style shelun \
  --interactive \
  --review-only
```

输出示例：

```
[review_only] 工作流已停在专家审阅阶段。会话文件: review_sessions/review_中韩关系_shelun_xxx.json
后续可使用 --load-review 继续生成完整报告。
```

---

### 模式四：从已保存会话继续生成报告

跳过检索、聚类、论点 LLM 生成，直接基于审阅后的 JSON 调用 `PlanWriteAgent`。

```bash
python tweet_clustering_report.py \
  --query "中韩关系" \
  --load-review "review_sessions/review_中韩关系_shelun_20260521_143022.json" \
  --report_style shelun \
  --output reports/
```

如需在继续写报告前**再次编辑**论点，加上 `--interactive`：

```bash
python tweet_clustering_report.py \
  --query "中韩关系" \
  --load-review "review_sessions/review_中韩关系_shelun_20260521_143022.json" \
  --interactive \
  --output reports/
```

---

### 模式五：仅重新打开已有会话审阅（仍不出报告）

```bash
python tweet_clustering_report.py \
  --query "中韩关系" \
  --load-review "review_sessions/review_中韩关系_shelun_xxx.json" \
  --interactive \
  --review-only
```

---

## CLI 参数说明

| 参数 | 说明 |
|------|------|
| `--query` | 检索关键词（必需） |
| `--interactive` | 启用专家命令行审阅 |
| `--review-only` | 只做到论点审阅并保存 JSON，不生成最终报告 |
| `--load-review <path>` | 从已有审阅会话 JSON 加载（跳过检索与聚类） |
| `--report_style` | `shelun`（社论）或 `gongwen`（公文） |
| `--output` | 报告输出目录或文件路径 |
| `--size` / `--eps` / `--min_samples` | 检索数量与 DBSCAN 聚类参数 |

**组合关系：**

| `--interactive` | `--review-only` | `--load-review` | 行为 |
|-----------------|-----------------|---------------|------|
| 否 | 否 | 否 | 自动生成论点 → 直接写报告 |
| 是 | 否 | 否 | 交互审阅 → `continue` 后写报告 |
| 是 | 是 | 否 | 交互审阅 → 仅保存 JSON |
| 任意 | 否 | 有 | 从 JSON 写报告（可加 `--interactive` 再改） |
| 是 | 是 | 有 | 从 JSON 进入交互，仅保存不写出报告 |

---

## 专家交互命令详解

进入交互模式后，提示符为 `专家审阅>`。输入 `help` 可再次查看帮助。

### 查看类

| 命令 | 示例 | 说明 |
|------|------|------|
| `list` | `list` | 列出所有聚类 ID、主题摘要、论点数、审阅状态 |
| `show` | `show cluster_0` | 展示该聚类完整论点、证据、代表 tweet 及格式化预览 |

聚类 ID 一般为 `cluster_0`、`cluster_1` 等（与 DBSCAN 标签对应）。

### 编辑类

| 命令 | 示例 | 说明 |
|------|------|------|
| `theme` | `theme cluster_0 中美领导人釜山会晤` | 修改聚类**共同主题** |
| `note` | `note cluster_0 需强调对半岛局势的外溢影响` | 添加/覆盖**聚类级**专家意见 |
| `edit` | `edit cluster_0 vp_1 title 会晤的战略意义` | 修改论点标题 |
| `edit` | `edit cluster_0 vp_1 explanation ......` | 修改论点解释 |
| `edit` | `edit cluster_0 vp_1 evidence 事实A（tweet 1）；事实B（tweet 2）` | 修改证据（分号分隔，可带 tweet 标注） |
| `expert` | `expert cluster_0 vp_1 专家认为应纳入供应链视角` | 为某论点添加**专家补充**段落 |
| `add` | `add cluster_0 新论点标题 \| 解释内容 \| 证据（tweet 1）` | 新增一条专家来源的论点 |
| `remove` | `remove cluster_0 vp_2` | 删除指定论点 |

**`add` 格式说明：** 用竖线 `|` 分隔三段——`标题 | 解释 | 证据（可选）`。证据中可用 `（tweet 1）` 标注来源。

### 流程控制类

| 命令 | 说明 |
|------|------|
| `approve` | 批准全部聚类 |
| `approve cluster_0` | 仅批准指定聚类 |
| `save` | 保存到默认路径 `review_sessions/review_*.json` |
| `save /path/to/custom.json` | 保存到指定路径 |
| `continue` | 完成审阅（可记录专家姓名），保存会话并**继续生成报告** |
| `quit` | 退出交互；若未 `continue`，主流程不会生成最终报告 |

---

## 审阅会话 JSON 结构

文件由 `ReviewSessionStore` 读写，主要字段如下：

```json
{
  "query": "中韩关系",
  "report_style": "shelun",
  "expert_name": "张三",
  "approved": true,
  "created_at": "2026-05-21 14:30:22",
  "updated_at": "2026-05-21 14:45:10",
  "stats": {
    "total_tweets": 122,
    "cluster_count": 4,
    "noise_count": 98
  },
  "clusters": [
    {
      "cluster_id": "cluster_0",
      "theme": "共同主题文本",
      "status": "approved",
      "expert_cluster_note": "聚类级专家意见",
      "raw_summary": "LLM 原始输出（保留备查）",
      "viewpoints": [
        {
          "id": "vp_1",
          "title": "论点标题",
          "explanation": "论点解释",
          "evidence": [
            { "text": "证据描述", "tweet_ref": 1 }
          ],
          "expert_note": "专家补充",
          "source": "llm"
        }
      ],
      "representative_tweets": [ "... 代表样本 ..." ],
      "cluster_tweets": [ "... 该聚类全部 tweet ..." ]
    }
  ]
}
```

`source` 取值：`llm`（模型生成）、`expert`（专家新增或补充）。

**说明**：保存审阅会话时**不会写入**聚类阶段附带的 `embedding` / `text_vector` 向量字段（由 `sanitize.py` 在构建会话与 `save` 时自动剔除），以减小 JSON 体积；加载会话后仅用于报告生成，无需向量。

---

## 在代码中调用

### 方式 A：使用封装好的工作流函数

```python
from modules.argument_review.workflow import run_argument_review_phase
from modules.argument_review import ReviewSessionStore

# cluster_results 来自 TweetClustering.cluster_tweets()
review_session, clusters, saved_path = run_argument_review_phase(
    llm=clustering_tool.llm,
    load_prompt_func=load_prompt,
    query="中韩关系",
    report_style="shelun",
    cluster_results=cluster_results,
    interactive=True,          # False 则跳过交互、自动批准
    review_session_path=None,  # 或传入已有 JSON 路径以加载
    stats={"total_tweets": 100, "cluster_count": 3, "noise_count": 10},
)

# clusters 可直接传给 PlanWriteAgent.generate(..., clusters=clusters)
```

### 方式 B：分步调用各组件

```python
from modules.argument_review import (
    ArgumentAnalyzer,
    ExpertReviewSession,
    ArgumentFormatter,
    ReviewSessionStore,
)

# 1. 生成结构化论点
analyzer = ArgumentAnalyzer(llm=llm, load_prompt_func=load_prompt)
session = analyzer.build_review_session(
    query="中韩关系",
    report_style="shelun",
    cluster_results=cluster_results,
)

# 2. 专家交互（interactive=False 时自动批准、不暂停）
expert = ExpertReviewSession(session)
session = expert.run(interactive=True)

# 3. 转为报告用 clusters
clusters = ArgumentFormatter.to_report_clusters(session)

# 4. 持久化
store = ReviewSessionStore()  # 默认目录: xzy_ReportGenerate/review_sessions/
path = store.save(session)
```

### 方式 C：从主脚本恢复报告生成

```python
from tweet_clustering_report import generate_report_from_review

result = generate_report_from_review(
    clustering_tool=clustering_tool,
    review_session_path="review_sessions/review_中韩关系_shelun_xxx.json",
    query="中韩关系",
    output_path="reports/",
    report_style="shelun",
    interactive=False,
)
```

---

## 与下游报告模块的衔接

审阅完成后，`ArgumentFormatter.to_report_clusters()` 会产出如下结构，供 `PlanWriteAgent` 使用：

```python
{
    "id": "cluster_0",
    "theme": "共同主题",
    "summary": "格式化后的 markdown 论点分析（含专家补充）",
    "viewpoints": [ ... ],           # 结构化论点列表
    "expert_cluster_note": "...",
    "review_status": "approved",
    "tweets": [ ... ]                # 最多 5 条样例 tweet
}
```

`summary` 字段保持与原先 `generate_argument_summary` 输出格式兼容，因此现有 `plan_write_agent.py` **无需修改**即可消费审阅后的结果。

---

## 使用 bash 脚本时的说明

若通过 `run_clustering_report.sh` 运行，可在脚本末尾的 `python` 命令中追加参数，例如：

```bash
CMD="python $PYTHON_SCRIPT --query \"$QUERY\" --interactive --review-only"
```

完整交互 + 出报告则去掉 `--review-only`，并保留 `--interactive`。

---

## 常见问题

**Q：非交互模式下会话会保存吗？**  
会。非交互时自动批准论点，并将会话写入 `review_sessions/`，便于事后追溯。

**Q：`continue` 和 `save` 有什么区别？**  
`save` 仅保存当前进度，不触发报告生成；`continue` 会要求确认（未批准的聚类会提示）、记录专家姓名、保存会话，并**放行**后续 Plan-Write 流程。

**Q：解析失败、viewpoints 为空怎么办？**  
`show` 会回退显示 `raw_summary`（LLM 原文）。可用 `theme`、`add` 手动补全，或直接 `edit` 修改字段。

**Q：审阅会话目录可以改吗？**  
可以。实例化时指定：`ReviewSessionStore(base_dir=Path("/your/path"))`。

---

## 相关文件

| 文件 | 说明 |
|------|------|
| `prompts/argument_summary_prompt.txt` | 论点生成 prompt 模板 |
| `tweet_clustering_report.py` | 主入口，集成 `--interactive` / `--review-only` / `--load-review` |
| `modules/plan_write_agent.py` | 审阅完成后的报告撰写模块 |
