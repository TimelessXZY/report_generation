# 澎湃事实素材30题：观点生成对比实验

本目录保存全部输入、代码快照、逐题输出、模型调用日志和外部评审。原项目代码不变。最终汇总见上级目录的实验报告；执行中以 `generation/`、`evaluation/` 实际文件为准，进度完成数不等于成功数。

|目录|内容|
|---|---|
|data|冻结的30题、原生输入、gold、材料来源与网页快照|
|source/project|实际项目算法的冻结副本|
|source/improved|单独的实验性v2，不能当成原项目结果|
|config|模型与开发/测试划分、rubric、v2变更哈希|
|generation|逐题观点、原生GameResult、逐调用请求/响应和token|
|evaluation|两位外部裁判、匿名输入、逐维分数和理由|
|analysis|逐题CSV、统计汇总、配对置信区间、待复核分歧|
|logs|运行日志、429失败归档、传输恢复记录|

运行使用项目虚拟环境，API凭证仅运行时从原项目配置读取，不复制到产物。

```bash
cd /home/admin2024/repos/report_gen/opinion_gen_exps/experiments/pengpai30_20261201_v1
PY=/home/admin2024/repos/xzy_ReportGenerate/.venv/bin/python
$PY -u code/resume_transport.py generate --split all
$PY -u code/resume_transport.py evaluate --watch
# v2先开发集，确认后冻结决策再跑测试集
$PY -u code/resume_transport.py generate_v2 --split dev
$PY -u code/resume_transport.py evaluate --watch --split dev --methods Ours_v2
$PY code/analyze.py --split dev --methods Ours_native B0 B1 B2 Ours_v2 --require-complete
# 完整结果具备后执行：
$PY code/analyze.py --split test --methods Ours_native B0 B1 B2 Ours_v2 --require-complete
$PY code/analyze.py --split all --methods Ours_native B0 B1 B2 Ours_v2 --require-complete
```

脚本支持续跑，已有成功响应复用缓存。若要完全独立重跑，复制目录后移走generation、evaluation、analysis与logs中的运行产物，保留输入和冻结配置。接口接收seed，但服务端是否完全确定不可保证；并发等待时间包含在当前计时里，不能当作独占延迟对比。

本轮测的是固定证据下的观点生成，不是检索或全文写作；不与历史7B模型、原100题或ArgGenBench分数横比。生产方法保留原阶段温度；baseline固定0.3，因此属于实际流程比较，并非所有内部解码设置完全相同的消融。

生成传输层 `code/token_transport.py` 使用跨进程滚动token预留（45k/min为客户端目标，不宣称实际服务端配额），429时自动降低并等待；最多8个生成请求在途，实际并发进一步受token预留约束。该层不修改请求payload。旧间隔限流实现与失败包保存在logs中。

开发阶段还验证了v3（v2之后增加证据复核与改写）。其进入测试的门槛在运行前记录到 `config/improved_v3.json`；判定保存在 `config/v3_decision.json`，没有达标则仅保留6题开发结果，不混入30题主表。

```bash
$PY -u code/resume_transport.py generate_v3 --split dev
$PY -u code/resume_transport.py evaluate --watch --split dev --methods Ours_v3
$PY code/analyze.py --split dev --methods Ours_v3 --output-label dev_v3 --require-complete
```

最终汇总由 `code/finish_run.py`、`code/report.py` 执行，独立核算见 `code/verify_results.py`；单独生成完整报告前，应先完成全部生成与评审。

逐题cost中的 `transport_retries` 仅记录Client层异常重试，不包含调度层内部恢复的429；后者以 `logs/transport_recovery.jsonl` 和 `logs/token_transport.jsonl` 为准。完整原始失败尝试仍在归档中。

v2恢复包装器将主线程的题间executor并发提高至8（原文件字面值为3，保留冻结快照），题内裁判并发不变；实际执行覆盖记录见各次 `logs/transport_recovery/*/question_concurrency.json`。全部方法仍共享token额度，不用并发排队耗时判断算法速度。

归档说明：最终检查清除了两份源码快照中继承自原项目的默认API密钥，运行时须提供凭据。实验输出和评分未修改；原始源码哈希检查发生在脱敏前，脱敏前后哈希见 `analysis/archive_redactions.json`，最终归档哈希见 `final_sha256_manifest.json`。后续运行旧audit脚本时，这两份源码与原冻结哈希的差异属于已记录的脱敏变更。
