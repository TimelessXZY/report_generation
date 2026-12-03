# COMPLETED — 2026-12-01

全部实验和报告已完成。下文仅为历史运行记录，无需重启。主实验150份生成、300份评审；v3仅开发集6份生成、12份评审，未晋级。源码归档脱敏见analysis/archive_redactions.json；最终报告位于../../多视角观点生成_30题对比实验报告_20261201.md。

# Continuation notes (operational, not results)

Active user task: Chinese Markdown report comparing real project method and prior B0/B1/B2; artifacts in this experiment and parent opinion_gen directory. Must finish, not just launch. Hope ours wins does not authorize manufactured results.

Main active foreground sessions after transport recovery: generation 78064, finish orchestration 22909 (child generates v2 test), original4-method external evaluation 74241, v2 external evaluation 89624, progress monitor 14057. Logs are redirected. No unrelated service stopped. Do not use nohup; detached jobs were killed. No subagents.

`code/finish_run.py` is running. It runs remaining v2 test then waits all5 methods (150 generations,300 judgments), runs analyze dev/test/all, audit, examples, report. `code/report.py` additionally calls independent `verify_results.py` before writing parent report. All scripts use project .venv Python. Report filename: ../../多视角观点生成_30题对比实验报告_20261201.md (relative to experiment root: parent-parent is opinion_gen).

Original project production code unchanged; source/project is frozen. source/improved v2 modifies roles, evidence visibility, revision and payoff. config/experiment.json, common.py, generate.py, generate_v2.py frozen: do not edit. Transport/evaluation-progress/analysis scripts can be fixed with records, preserving prompts/scores.

V3 is a development-only exploration, now FINISHED and NOT PROMOTED. It adds evidence audit+revision to v2 output. Threshold preregistered locally before v3 inference: dev Q>=4.1423611111 and ASD>=.1247892823 (best baselines). Actual6dev Q3.9768518519, ASD.1600777035, failed Q. config/v3_decision.json promote=false. Do not run its test or lower gate. Its12 extra judgments and6outputs stay in artifacts, examples, report section8. Main report remains5methods. V3 promotion process21653 finished normally. No further model tuning/test peeking has occurred. V2 test frozen before test score inspection.

TPM429 initial failures archived in logs/transport_recovery. First interval limiter still burst-limited. Current generation wrapper token_transport.py uses cross-process45000 token reservation target, adapts down on429, maximum8 actual in-flight requests (limited further by reservations). Original max_tokens4096 and all payloads unchanged. API responses take20–50s, so full run is slow. All successful call caches reused. Identical B1 calls can cache within5 logical rounds; report explicitly says not independent resampling. Cost table saved-success usage is not full billing (interrupted in-flight calls/probes excluded).

Evaluate watcher originally collided on progress.json.tmp. code/evaluate.py fixed to unique progress_<split>_<methods>.json, protocol unchanged. Original4 watcher still old single progress.json but other watchers use unique paths. V3 dev watcher was resumed and completed all12. No scores overwritten. Need watch for any further runtime errors.

Analysis: Q sixdims across2 blinded external models, per-question macro. ASD BGE-large-zh-v1.5 fixedlocalnormalized vectors; Distinct2; VYR fourdims>=3; N/N_valid,length,citations,cost. Missing transport results are pending, never Q0; structural/empty algorithm outputs Q0, invalidD NA. Pair bootstrap2000 byquestion, all andbothN3/N4; no multiplicity correction. RPR/K/UOR NA uncalibrated. All quality provisional: no independent human calibration/arbitration. External judges DeepSeek-V3, GLM4-32B, generatorQwen2.5-72B. Prior7B/ArgGen English scores NOT directly comparable.

At ~01:59, main progress native14/30,B0 16,B1 8,B2 13,v2 9; judges caught up. Read PROGRESS.md/logs/live_progress.json rather than perrunner progress. Original current100->30 dataset and facts already validated previous turn; all data/selected source snapshots copied here.

Final steps: wait all to finish; inspect final report and actual numbers, repair demonstrated errors only. Independent verifier recomputes all Q/VYR/ASD/Distinct2/macro/bootstrap from original records, no analyze helper reuse. Check any report failure log. Check local Markdown links, secrets (read credential runtime without printing), and final hashes. Add final work log counts: main150/300 plusv3dev6/12=156 generations,312 judgments. Report limitations and true outcome, no claim guaranteed win. Final user response concise Chinese with report link and main outcome.

Validation skill used: data-analytics:validate-data standard scope, no external publication. Shared criteria read; user explicit Markdown/local output overrides Data app defaults. Need concise readiness-with-caveats in report/final. No independent human validation claimed. Frequent meaningful Chinese commentary while waiting.

At ~02:07, gracefully drained all in-flight generator calls (DRAIN_COMPLETE) before changing transport to FIFO and counting actual tokens at response completion. Output reservation estimate2048; actual API max_tokens remains4096. This avoids starvation of long B1/v2 revision calls. Active main5-method output count64/150 at02:02; continue waiting. V3 false gate unchanged.

At02:35, drained all in-flight requests again, then restarted ONLY v2+finish to raise v2 question-level concurrency from3 to8 through wrapper executor override; internal judge workers and all payloads unchanged. Original generation78064 kept running. New finish session22909. All limiters FIFO/token-budget remain unchanged.

At~02:55 primary progress106/150 (native21,B0 26,B1 21,B2 23,v2 15). Main report now invokes verify_results.py then plot_results.py (scientific PNG/SVG scatter of Q vsASD). After completion, inspect analysis/test/quality_diversity.png via view_image and Markdown links before final. Dev independent verification passed all30 question-method rows and36 paired comparisons (logs/verify_dev.log). Report main table includes ASD_valid and N_valid; Distinct2 in auxiliary table.
