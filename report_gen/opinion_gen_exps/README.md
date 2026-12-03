# 观点生成实验

代码、数据快照、生成结果、评分和运行日志统一存放在本目录。基础调研、实验方案及算法说明见[文档目录](../research/docs/opinion_gen/README.md)。

|目录或文件|内容|
|---|---|
|[baseline](baseline/README.md)|P1—P4公开baseline适配、单轮对比实验与运行记录|
|[公开baseline实验报告](baseline/results/公开baseline补充实验报告.md)|最新六种方法的结果、模型与评分说明|
|[experiments](experiments/方法实现与实验结果汇总.md)|项目原版、v2与B0/B1/B2的实验快照及方法汇总|
|[原30题实验报告](多视角观点生成_30题对比实验报告_20261201.md)|此前30题实验结果|
|[optimization](optimization/diagnosis_20261201/原因分析与优化方案.md)|落后原因分析、诊断代码与优化方案|
|`runners/`、`configs/`、`evaluation/`、`results/`|此前ArgGenBench实验代码和产物|

目录迁移映射及文件校验记录见[DIRECTORY_MIGRATION_20261201.json](DIRECTORY_MIGRATION_20261201.json)。原始请求、日志及冻结配置保留历史内容，其中的旧绝对路径可按迁移映射定位；不要把目录调整误认为重跑实验。

## 此前ArgGenBench实验

依据[ArgGenBench实验方案](../research/docs/opinion_gen/ArgGenBench_多视角观点生成实验方案.md)实现。实验进度与实际结论见 [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)，流程与生产代码差异见 [docs/IMPLEMENTATION.md](../research/docs/opinion_gen/ArgGenBench_实验实现说明.md)。原始 benchmark 不修改。

## 运行

使用已验证的 `/home/admin2024/repos/xzy_ReportGenerate/.venv/bin/python`，需要空闲约20GB GPU 显存。不要同时开启两个 runner。

```bash
PY=/home/admin2024/repos/xzy_ReportGenerate/.venv/bin/python
$PY -m unittest discover -s tests -v
$PY runners/run.py --config configs/v4.json --split dev --limit 2 --run dev_v4
$PY runners/run.py --config configs/frozen.json --split pilot --run pilot_v4
$PY evaluation/score.py export pilot_v4
$PY evaluation/score.py summary pilot_v4
```

相同命令可断点继续，但配置/代码/数据/样本必须与 manifest 完全一致；若要修改，创建新版本和 run。失败行保留，不会自动重生成。单次模型异常无隐式重试，避免把解析错误当有效分数。

## 外部评分

`results/<run>/evaluation/IF_order0.jsonl` 等四个包仅含匿名 pair_id、题目、两答案与 rubric。不要向评审提供 mapping、方法、已评结果或汇总表。每条保存 `pair_id, dimension, winner (A/B/tie), reason` 至 `evaluation/judgments.jsonl`，另存 `judge_metadata.json`（实际可知模型标识、日期、会话隔离情况、rubric版本）。运行 summary 校验并还原顺序。全包完成前 summary 仅报告已评子集 n，不充当全量得分。

正式803条：`--split full`；消融：`--methods no_debate no_judge no_selection`；预选100条重复：`--split repeat` 并为各次使用独立冻结 seed 配置。若试跑后调参，必须先排除试跑主题并另建明确数据配置，不能直接使用完整 full 模式声称无污染结果。

`outputs.jsonl` 包括答案、计词、内部候选/淘汰、成本与失败；`traces/` 包括每次输入输出；`source/` 为精确运行源码；`summary.json` 与 `bootstrap.json` 为机器可读得分与主题 bootstrap 差异区间。

`results/service_restore.private.json` 是临时服务恢复所需的私密环境，严禁分享。完成 GPU 任务后运行 `runners/service_control.py` 恢复原 Web 服务。

## 本轮运行位置

- `results/dev_v1/`、`dev_v2/`、`dev_v3_length/`、`dev_v4/`：开发迭代，不作为公开测试得分。
- `results/pilot_v4/`：固定50题、200篇答案的实际试跑；`progress.json` 为进度，`SUMMARY.md` 每45秒更新一次本地指标。
- `results/pilot_v4_first4/`：预先固定前4题的阶段性外评快照（完成后生成），与50题的最终结果分开。
- `results/supervisor.log`：任务完成和服务恢复日志。若需终止试跑，向 `results/supervisor.pid` 指定的进程发送 SIGTERM；监督器会停止推理并恢复服务，避免直接杀死 GPU 子进程而绕过恢复逻辑。

当前有效试跑为 `results/pilot_v4_patch1/`，它继承原 `pilot_v4` 已完成的40篇并修复长度解析；不要把两个目录相加。原始首4题外评仍有效。详见 EXPERIMENT_LOG.md 的 patch1 记录。
