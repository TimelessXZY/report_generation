# 公开 baseline 复现与补充实验

本目录复现文档中P1—P4的核心流程，适配中文、基于材料的多观点任务。全部方法诚实比较，不因成绩高于我们的方法而删除步骤、减少材料或降低配置。原始30题的24题结果已经查看，本轮是补充描述性实验，不能称新的独立测试。

|方法|执行机制|公开源码与适配|
|---|---|---|
|P1 Best-of-5|独立生成5份完整答案，内部裁判选择整份答案并原样返回|直接加载Creative-MAD的CW_SoM类算法方法；替换API接口与任务输入|
|P2 Hetero-MAD|从原7种persona随机抽5种，独立生成，再全连接交换观点、同步修订2轮，最后选优|直接加载CW_MAD_Heto_Persona类；每题每次重复的角色抽样种子固定，保留原英文persona与提示词|
|P3 Creative-MAD|分析、情感、批判、类比、实践5个认知视角；2轮修订，每轮各看语义最远的2个同伴；最后选优|直接加载CW_MAD_Cognitive类；同伴选择embedding替换为本地中文BGE-large-zh-v1.5，512 token截断；保留原提示词、通信与选优|
|P4 SuperWriter-Agent任务适配版|任务设计→2轮设计检查/修订→大纲生成/检查/修订→提取要点→逐条计划与写作→逐条检查与修订|依据官方中文MainAgent流程重实现；长文章段落改成观点对象，移除不适用的400字整文门槛；每阶段可见同一原材料。未使用SuperWriter-LM或DPO|

P1—P3通过AST加载固定版本的原类方法，绕过原项目的部署配置与网络封装，不执行其训练或评估工具。它们是公开方法的任务适配，不是原论文数值复现。P4改写了任务提示词，修复原脚本请求参数不匹配、返回元组混入规划等接口问题，保留实际主流程。详见[适配代码](code/adapters.py)及[公开版本记录](config/upstream.json)。

## 预先固定的实验安排

- 数据：沿用30题输入；先用6题开发题检查流程，冻结后补跑原24题。题目、日期、事实材料不变，不加载gold，不额外检索。
- 底座：Qwen2.5-72B-Instruct，生成温度0.3；P2/P3的最终选优保留原实现温度0.2；单次上限4096 tokens。未按结果调整参数。
- 输出：3—4条观点，证据不足允许少提；每条标题10—20字、理由50—150字、至少一个材料ID。格式不合规和空输出保留；最终JSON可统一进行一次纯格式修复并计费，不按外部得分重写。
- 重复：仅natural_r1一次生成，第二、三轮已按用户要求取消；不同run_id/种子/逐调用序号隔离缓存。相同初始提示的5个候选是5次独立API请求；中断恢复才使用本次调用缓存。服务端不保证seed确定性。
- 我们的方法：同样运行冻结的Ours_native、Ours_v2各一次，不估计重复波动；不根据本轮分数优化。
- 外部评审：沿用DeepSeek-V3与GLM-4-32B及完整rubric，隐藏方法、角色和内部评分。Q/VYR是未经人工校准的暂定分；ASD只是语义差异。
- 本批首先运行自然配置。**尚未完成等token预算比较、未查看的新题集和人工仲裁，不能声称已完成这些扩展验证。** 不以人为限制某个baseline来证明领先；如做预算约束，须对所有方法使用同一规则，另列结果。
- CriticalBrew是质询模块对照，PWR仓库缺实现，Debate-to-Write在原文中未列主推荐；本批不把它们冒充完整生成baseline。

## 运行

Python环境：`/home/admin2024/repos/xzy_ReportGenerate/.venv/bin/python`。凭据运行时读取原项目webapp/config.py，不复制到实验产物。

```bash
cd /home/admin2024/repos/report_gen/opinion_gen_exps/baseline
PY=/home/admin2024/repos/xzy_ReportGenerate/.venv/bin/python
# 一次性准备目录（已有运行不要重复setup，以免覆盖冻结配置）
# "$PY" code/setup.py
export BASELINE_RUN_ROOT="$PWD/runs/natural_r1"
"$PY" code/test_adapters.py
"$PY" code/generate.py --split dev
"$PY" code/generate.py --split test
"$PY" code/run_ours.py --method Ours_native
"$PY" code/run_ours.py --method Ours_v2
"$PY" code/evaluate.py --split all --methods P1 P2 P3 P4 Ours_native Ours_v2
"$PY" code/analyze.py --split test --methods P1 P2 P3 P4 Ours_native Ours_v2 --require-complete
```

本次只运行r1，r2/r3已取消。逐次结果、原始请求响应、token用量、双裁判评分、失败记录放在runs/对应目录；生成失败不能悄悄剔除，网络故障不视为质量0分。日志及进展见WORK_LOG.md和STATUS.md。

## 本次后台运行

后台运行单元为 `opinion-baselines-single-20261201.service`，控制进程直接由用户级systemd托管，接管已有生成和评审进程，不重复调用。完整编排入口是 `code/orchestrate.py`，按一次运行依次执行开发流程验证、原24题描述性补跑、原版/v2重跑、外部评审及统计。开发验证只检查执行与解析，不根据质量分决定晋级。

```bash
systemctl --user status opinion-baselines-single-20261201.service
journalctl --user -u opinion-baselines-single-20261201.service -n 30 --no-pager
cat STATUS.md
```

自动汇总成功后报告写入 `results/公开baseline补充实验报告.md`；在此之前不能把进度表当成最终结果。守护服务和原控制进程的详细记录分别见系统日志、`orchestration.log`（需要恢复时为`orchestration_resume.log`）。中断的在途请求可能产生未落盘用量，成本表不是完整账单。

当前总量为30题×6方法×1次＝180份生成，双裁判共360份评审。调度以config/execution_plan.json为准；历史冻结experiment.json中的repeats=3不再生效，算法配置保持原样。控制日志查看当前systemd单元的journal。

2026-12-01开发接口修复：P4单条写作/修订若返回多条，允许一次明确的输出粒度修复，不按分数挑选，保留原回复且额外调用计入成本；若仍不合规，记录失败。调度终态见RUN_STATE.json，失败时STATUS.md会明确注明停止。

目录迁移后，所有代码使用本目录作为基准。原systemd单元是已结束的临时运行记录，可能已被回收；历史日志保留旧路径。需要重新执行编排时，在当前baseline目录运行`/home/admin2024/repos/xzy_ReportGenerate/.venv/bin/python code/orchestrate.py`，现有成功输出会被复用。
