# 100 篇社论 Checklist 标注台

运行（依赖 Flask，现有 Python 环境已具备）：

```bash
cd /home/admin2024/repos/report_gen/benchmark
python annotation/app.py --port 5001
```

浏览器访问 http://localhost:5001 。局域网可用服务器 IP 加端口 5001。该服务面向受信任标注员，默认监听 0.0.0.0；仅本机使用可传 `--host 127.0.0.1`。HTML 由本地 Python 服务提供，不能通过双击 HTML 完成服务器文件保存。

## 操作

1. 默认在同一网页展示全部 100 篇，每篇一行：左侧完整真实社论，右侧逐条 checklist。
2. 可按题号、标题、议题、类别搜索，也可筛选待确认、已确认或有未保存修改的文章。
3. 每条细则可编辑维度 D1–D9、检查要求和评分细则；可单独删除，也可添加新项。
4. 点击文章对应的「确认并保存本篇」写入 JSONL。浏览器刷新后仍可读回已确认内容；保存前离开页面会提示存在未保存修改。
5. 「导出 JSONL」下载服务器已保存的完整 100 篇记录，包括尚未确认的初始化条目。未点击确认的当前页面编辑不进入导出文件。

原始 benchmark 没有逐篇 checklist。初始条目由该篇 `input.sections` 内容（按分号拆分）及 `pengpai_rubric_0_5.md` 中九个维度的完整 0–5 分锚点构成，属于待审核初稿，不是人工确认结果。素材项用于 D1 覆盖度检查，不独立累计分数。标注员可继续将细则拆细、改写为该篇专用的要求。页面是评分细则编辑工具，不是对文章进行打分。

## 保存格式

源文件 `pengpai_shelun_benchmark_100.jsonl` 保持原样。首次确认后生成：

`benchmark/pengpai_shelun_benchmark_100_annotated.jsonl`

每行保留原始的 `benchmark_id`、`instruction`、`input`、`reference_output`、`metadata` 字段，并新增：

```json
{
  "checklist": [
    {
      "id": "content-1-1",
      "dimension": "D1",
      "criterion": "覆盖以下素材信息……",
      "scoring": "核对信息是否保留、遗漏或含义反转……",
      "origin": "input.sections"
    },
    {
      "id": "rubric-D6",
      "dimension": "D6",
      "criterion": "澎湃语言与语体符合度（15%）",
      "scoring": "- 5：……\n- 4：……\n……",
      "origin": "pengpai_rubric_0_5.md"
    }
  ],
  "annotation": {
    "status": "confirmed",
    "revision": 1,
    "annotator": "姓名或编号",
    "confirmed_at": "2026-10-16T00:00:00+00:00"
  }
}
```

未确认文章 `annotation` 为 `{"status":"pending","revision":0}`。`origin` 记录初始化来源，新增条目为 `manual`；是否经过人工确认以文章级 `annotation.status` 为准。确认时间为 UTC，网页以本地时间展示。保存使用原子替换，避免半行文件；同一服务中的并发保存使用锁和文章版本校验，遇到冲突返回 409。请只运行一个本工具服务进程，不要同时手动编辑输出文件。

接口：`GET /api/articles`、`PUT /api/articles/<benchmark_id>/checklist`、`GET /api/export`。

验证（测试写入临时目录，不修改正式标注结果）：

```bash
cd /home/admin2024/repos/report_gen/benchmark
python -m unittest discover -s annotation -v
```
