# 报告生成系统 Web 可视化界面

基于 Flask 的前后端一体可视化界面，封装了项目已有的报告生成与文风模版生成能力。

## 功能

1. **主界面数据概览**：展示 Elasticsearch 中文章索引与段落索引的文档数量、连接状态。
2. **报告生成**（页签一）：
   - 输入报告主题、选择报告风格（社论 / 公文）；
   - 分阶段展示进度：查询改写与检索 → 段落聚类 → 多角色观点生成 → 规划与写作；
   - 生成过程中产出「观点生成文档」，可在线查看并**下载为 Word 文档**；
   - 生成完毕后展示「最终报告」，同样可**下载为 Word 文档**。
3. **写作模版生成**（页签二）：
   - 选择社论样本来源（如 pengpai / zaobao），由大模型提炼文风写作指导；
   - 在线查看结果并下载为 Word；可浏览历史已生成模版。

## 启动

```bash
cd xzy_ReportGenerate
bash webapp/run_webapp.sh
# 或
python -m webapp.app
```

默认监听 `http://0.0.0.0:5000`。

## 配置

所有配置见 `webapp/config.py`，均可通过环境变量覆盖，默认值与
`run_clustering_report_clean.sh` / `run_style_guide.sh` 保持一致：

| 环境变量 | 说明 | 默认 |
| --- | --- | --- |
| `RG_WEB_HOST` / `RG_WEB_PORT` | Web 监听地址/端口 | `0.0.0.0` / `5000` |
| `RG_ES_HOST` / `RG_ES_PORT` | Elasticsearch 地址 | `localhost` / `9201` |
| `RG_PARAGRAPH_INDEX` | 段落索引名 | `zaobao_paragraphs_new` |
| `RG_ARTICLE_INDEX` | 文章索引名 | `zaobao_articles` |
| `RG_MODEL_PATH` | 向量模型路径 | bge-large-zh-v1.5 |
| `RG_REPORT_LLM_API_KEY` 等 | 报告大模型配置 | 见 config.py |
| `RG_STYLE_LLM_API_KEY` 等 | 文风大模型配置 | 见 config.py |

## 说明

- 报告生成涉及向量模型加载与多轮大模型调用，首次请求会加载 BGE 向量模型，耗时较长属正常现象。
- 任务在后台线程执行，前端通过轮询接口获取进度，无需保持页面焦点。
- Word 文档由内置的轻量级 Markdown→docx 渲染器生成（`python-docx`）。

## 文风控制 Benchmark（页签三）

- 顶部展示九维 Rubric：权重、原始 0–5 分评分锚点、加权公式、门控上限与等级规则。
- 按原 benchmark 顺序选取前 10 个不同议题类别的首题，不按模型分数挑选。每个案例并排展示 Qwen2.5-7B-Instruct 训练前与 LoRA v2 训练后的生成全文。
- 标注每篇最终分（满分 100）、九维分数（各满分 5）、等级及训练前后分差；逐维评分理由可展开查看。
- 支持题号/议题/类别搜索；手机上两篇文章纵向排列，全文默认显示。
- 展示使用离线结果，不加载模型权重、不调用推理接口。参考答案不作为生成输入。
- 数据快照位于 `webapp/data/benchmark.json`；接口为 `GET /api/benchmark`。原始结果更新后执行以下命令，再重启服务：

```bash
python webapp/data/sync_benchmark.py --source /home/admin2024/repos/report_gen/benchmark
bash webapp/run_webapp.sh
```

快照可随项目迁移，网页运行不依赖原研究目录。评测采用已有 GPT-5.5 单轮评审记录，自动评分需结合人工判断；页面展示评分理由与触发的门控上限，便于复核。

## Agentic 流程与 LoRA v2 最终写作

网页与命令行共用 `tweet_clustering_report_clean.generate_report`，流程如下：

```text
用户主题 → 查询改写 → 文章/段落向量检索 → DBSCAN 聚类
→ 话题 Persona / 多角色观点 → 两轮质询修订 → 双裁判事实核验与筛选
→ 内容规划 → 带来源的无风格结构化草稿 → 本地 Qwen2.5-7B + LoRA v2 全文写作
→ 只读事实与覆盖核查 → 网页展示 / Word 下载
```

网页「最终写作方式」可为每个任务独立选择：

- **文风控制模型**（`writing_mode=lora`）：将材料整理为结构化草稿，再用 LoRA v2 写整篇社论；远程模型只核查，不重写最终文章。
- **API 模型**（`writing_mode=api`）：保留原 Plan–Write 流程，由 API 模型分节写作、统稿与润色。社论和公文均支持。

两种模式共用前序检索、论证与事实裁判。社论默认选 LoRA，公文仅支持 API。网页请求、`generate_report` 和 `PlanWriteAgent.generate` 均接收 `writing_mode` 参数；显式选择优先于环境默认。未指定时可用 `RG_EDITORIAL_WRITER=legacy` 将默认社论写作设为 API。

### 运行环境

本机现有 `conda hf-env` 的 PyTorch 2.5.1 / CUDA 12.1 可在 RTX 4090 与当前驱动上运行。项目 `.venv` 基于这个 conda 环境，通过 `--system-site-packages` 复用现有 PyTorch，并安装 `requirements-controller.txt` 中的补充依赖；不更改原 conda 环境。

```bash
cd /home/admin2024/repos/xzy_ReportGenerate
bash webapp/run_webapp.sh  # 自动优先使用项目 .venv
# 命令行示例
.venv/bin/python tweet_clustering_report_clean.py --query '新加坡人工智能产业发展与治理' --size 20 --eps 0.3 --min_samples 2 --report_style shelun --writing_mode lora --output reports/
# 原 API 写作：将上面的 --writing_mode lora 改为 --writing_mode api
```

重建补充环境（本机现有 conda 环境）：

```bash
/home/admin2024/anaconda3/envs/hf-env/bin/python -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements-controller.txt
```

现有 BGE 权重是旧 `.bin` 格式。已使用原兼容 conda 环境将可信本地模型另存为 safetensors，保存在 `.runtime/bge-large-zh-v1.5`；网页配置和命令行默认优先使用该副本，原模型保持不变。若复制项目到新机器，应一起带上此目录，或在原兼容环境运行 `scripts/prepare_vector_model.py`。该脚本仅用于已知可信的本地 checkpoint，不要用于来源不明的文件。

### 配置

| 环境变量 | 默认值 / 作用 |
| --- | --- |
| `RG_CONTROLLER_BASE_MODEL` | 项目同级 `models/Qwen2.5-7B-Instruct` |
| `RG_CONTROLLER_ADAPTER` | 项目同级 `models/Qwen2.5-7B-Instruct-pengpai-lora-v2` |
| `RG_CONTROLLER_DEVICE` | `cuda:0` |
| `RG_CONTROLLER_MAX_INPUT_TOKENS` | `2048`，与 benchmark 输入预算一致；超限不截断事实 |
| `RG_CONTROLLER_MAX_NEW_TOKENS` | `2048`，达到上限但未结束则报告失败 |
| `RG_EDITORIAL_WRITER` | 未指定 writing_mode 时的默认模式；`legacy` 表示 API，网页显式选择优先 |
| `RG_FACT_JUDGE_WORKERS` | `3`，并行核验独立观点；每个观点仍保留双裁判独立评分 |
| `RG_VECTOR_SEARCH` | `auto`，索引支持时使用 HNSW 近邻检索；`exact` 使用原精确向量评分 |
| `RG_MODEL_PATH` | 可覆盖 BGE 向量模型路径 |
| `PYTHON` | 可覆盖启动脚本使用的 Python |

上游规划仍使用现有 `RG_LLM_*` 配置。本地 LoRA 使用 BF16、贪心解码，模型按需加载后复用。网页报告队列最多 8 个待处理/运行任务，单任务顺序执行，避免共享检索模型与 GPU 的并发争用；保留最近约 50 个完成任务供查询。刷新页面会恢复当前任务，服务重启后旧内存任务失效，可重新提交；磁盘产物不受影响。服务建议保持单进程运行，多个 Web worker 会各加载一套模型与任务队列。

### 材料格式与事实追踪

输入严格使用训练时模板：固定 instruction + `【无风格结构化写作草稿】` + JSON：

```json
{"topic":"议题","sections":[{"id":1,"function":"事件引入","draft":"来源支持的中性事实"}]}
```

实际草稿为 4–7 节，功能标签与训练集一致。只取筛选通过或条件通过且带证据引用的观点；资料整理时由程序按来源 ID 取回原文引文，校验数字及 token 预算，并调用上游模型复核事实支持。最多两次整理尝试，不通过则使用带来源的摘录草稿（`extractive_fallback`），而不是编造中间材料。摘录草稿可能保留原素材的语气，质量可能低于通过复核的中性草稿；网页统计和中间产物记录具体模式。资料不足时明确失败。

每次运行的 `review_arguements/<时间戳>_<主题>/` 保存：

- `retrieved_paragraphs.json`：原始检索段落。
- `agentic_shelun.json` / `arguments_shelun.md`：论证过程和可下载的观点文档。
- `controller_input.json`：真正送入 LoRA 的 instruction 和 input。
- `draft_provenance.json`：草稿来源、引文、整理模式及校验错误。
- `controller_output.json`：LoRA 原始生成文章和推理信息。
- `final_audit.json`：最终文章事实、遗漏与数字核查。

最终完整报告保存到 `reports/`。网页展示真正使用的写作模型、事实核查提示和可展开的结构化输入。写作失败时任务为 failed，已完成的观点文档仍能下载。自动事实核查可能误判或漏判，不构成事实正确性保证；它不会自动重写 LoRA 的文章。

回归验证：

```bash
.venv/bin/python -m unittest discover -s tests -v
```
