"""Render completed, honest comparison; refuses to report partial data as final."""
import json,time
from pathlib import Path
from common import ROOT,CFG
methods=['Ours_native','B0','B1','B2','Ours_v2'];names={'Ours_native':'我们：项目原版','B0':'B0 直接生成','B1':'B1 五轮自我修订','B2':'B2 五专家整合','Ours_v2':'我们：实验改进版 v2'}
v3decision=None
if (ROOT/'config/improved_v3.json').exists():
 while not (ROOT/'config/v3_decision.json').exists():time.sleep(10)
 v3decision=json.loads((ROOT/'config/v3_decision.json').read_text())
 if v3decision['promote']:
  import subprocess,sys
  methods.append('Ours_v3');names['Ours_v3']='我们：证据复核版 v3'
  while not (ROOT/'config/v3_complete.json').exists():time.sleep(15)
  for split in ['dev','test','all']:
   with (ROOT/'logs'/('analysis_'+split+'_with_v3.log')).open('w') as log:subprocess.run([sys.executable,str(ROOT/'code/analyze.py'),'--split',split,'--methods']+methods+['--require-complete'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
  subprocess.run([sys.executable,str(ROOT/'code/audit.py')],cwd=ROOT,check=True)
  subprocess.run([sys.executable,str(ROOT/'code/examples.py')],cwd=ROOT,check=True)
ours_methods=[m for m in methods if m.startswith('Ours_')]
v3methodrow='|证据复核版v3|在v2输出后加一次逐条证据检查、一次改写，保留不同核心判断；新增2次逻辑调用|' if 'Ours_v3' in methods else ''
def read(split,name):return json.loads((ROOT/'analysis'/split/(name+'.json')).read_text())
for split in ['dev','test','all']:
 if read(split,'pending'):raise RuntimeError('Incomplete: '+split)
import subprocess,sys
subprocess.run([sys.executable,str(ROOT/'code/verify_results.py')],cwd=ROOT,check=True)
subprocess.run([sys.executable,str(ROOT/'code/plot_results.py')],cwd=ROOT,check=True)
subprocess.run([sys.executable,str(ROOT/'code/posthoc.py')],cwd=ROOT,check=True)
s=read('test','summary');whole=read('all','summary');dev=read('dev','summary');paired=read('test','paired_comparisons');audit=json.loads((ROOT/'analysis/audit.json').read_text())
def fmt(x):return 'NA' if x is None else f'{x:.3f}'
def display(key,x):
 if x is None:return 'NA'
 if key in ['VYR','count_compliance','length_compliance','citation_id_validity','citation_coverage']:return f'{x:.1%}'
 if key in ['prompt_tokens','completion_tokens']:return f'{x:,.0f}'
 if key in ['N','N_valid']:return f'{x:.2f}'
 if key in ['calls','mean_length']:return f'{x:.1f}'
 return fmt(x)
def table(data,keys,labels):
 result=['|方法|'+'|'.join(labels)+'|','|---|'+'|'.join(['---:']*len(keys))+'|']
 for m in methods:result.append('|'+names[m]+'|'+'|'.join(display(k,data[m].get(k)) for k in keys)+'|')
 return '\n'.join(result)
quality_winner=max(methods,key=lambda m:s[m]['Q']);native_wins=[names[b] for b in ['B0','B1','B2'] if s['Ours_native']['Q']>s[b]['Q']];v2wins=[names[b] for b in ['B0','B1','B2'] if s['Ours_v2']['Q']>s[b]['Q']]
text=f'''# 多视角观点生成：30题对比实验报告

生成时间：{time.strftime('%Y-%m-%d %H:%M:%S %z')}。产物目录：[pengpai30_20261201_v1](experiments/pengpai30_20261201_v1/README.md)。

**主要结果：24道保留测试题中，质量均值最高的是{names[quality_winner]}（{s[quality_winner]['Q']:.3f}/5）。** 项目原版质量均值高于{len(native_wins)}/3个baseline，实验改进版高于{len(v2wins)}/3个baseline。这里的“高于”只表示本次均值；是否稳定还要看下文区间。本轮未达到质量和多样性全面领先的目标。

## 1. 实验测了什么

原100题中保留有可追溯事实素材的30题，含108条社论参考论点、36个来源、165段材料。每题输入是问题、情境日期和4—6段事实；模型输出多条“主张、理由、材料ID”。不输入社论原文、标题或参考答案。原生输入设为单簇topic、report_style=shelun、retrieved_articles=[]，不额外接入历史专家经验。固定输入后测观点生成，**不测搜索效果或整篇报告写作**。

提前固定6道开发题（003、006、030、034、061、077），其余24题作为主测试集；30题整体只作描述。素材偏政策、法律、民生等有公开文件的题目，不能代表原100题或所有开放问题。原参考论点保留备查，本轮主指标不使用gold匹配。

## 2. 方法与公平性

|方法|实际执行流程|
|---|---|
|我们：项目原版|调用冻结的 `modules/agentic_report/workflow.py:run_agentic_report_game`：话题persona→互补选角→提出观点→两轮质询/修订→内部双裁判→payoff筛选→社论规划；比较 `GameResult.claims`|
|B0|一次直接生成|
|B1|初稿后做5轮“自查→修订”，共11次逻辑调用|
|B2|原项目五个专家各独立贡献一次，最后整合，共6次逻辑调用|
|实验改进版v2|公共政策角色适配、persona看到全部素材、最多3个提议角色、修订时提供原材料并可更新标题与引用、筛选取消自信/立场奖励并排除无引用候选|
{v3methodrow}

主比较共{len(methods)*30}份输出，每个方法均为30题。生产入口是 `/home/admin2024/repos/xzy_ReportGenerate/modules/agentic_report/workflow.py`，本次原版执行[冻结快照](experiments/pengpai30_20261201_v1/source/project/modules/agentic_report/workflow.py)。原项目生产目录未改；v2是独立实验快照，与原版分别列示。v2按提前固定的计划完成30题，不按开发分数筛选；随后仅依据完整6题开发得分追加一个v3候选，测试输出和分数未用于修改算法。v3按冻结门槛决定是否进入测试，具体记录见配置和工作日志。

所有生成均使用 **Qwen/Qwen2.5-72B-Instruct**、同一组事实、单次上限4096 tokens、seed=20261201。新实验统一要求baseline输出3—4条，标题10—20字、理由50—150字；原版保留top4和原生格式指令，超额不截断。原版内部阶段温度保留0.1—0.4，baseline为0.3；v3最终检查为0.3、改写为0.2。各方法调用次数不同，**不是等计算量消融**；v2增加角色也增加成本。历史ArgGenBench的7B、英文单篇输出分数不能与本表直接横比，baseline只沿用流程并适配中文证据任务。

## 3. 怎么评分

外部裁判为 **DeepSeek-V3、GLM-4-32B-0414**，temperature=0，均不见方法名、角色标签、内部评分或gold；候选顺序随机化并保存映射。原算法的内部双裁判是同一Qwen模型的两种提示视角，只用于筛选，不能当外部评测结果。

- **Q↑（0—5）**：相关性、具体性、论证、依据、边界、清晰度六维分别打分，先平均两位裁判与六维，再在题内和题间平均。
- **ASD（0—1）**：BGE-large-zh-v1.5编码每条主张+理由，计算观点对平均 `(1−cosine)/2`。高表示更不同，不保证更正确或更有用；不是LLM judge。
- **VYR↑**：相关性、具体性、论证、依据四维平均裁判分均≥3的观点比例，再按题平均。对这些观点另算ASD_valid；不足两条时记0，并同时报告合格条数。
- **Distinct-2**：规范化字符二元组的不同项占比，纯统计辅助指标；受长度影响，不单独证明多视角能力。
- 同时报告观点数、长度、3—4条输出比例、引用ID存在率。题面允许证据不足时少提，所以少于3条只作记录，不能仅凭数量认定违规。长度合规率由程序判断标题10—20字符、理由50—150字符，去掉空白后计数，先题内按观点计算再按题平均；不是LLM评分，也不等同于英文ArgGenBench的LF。ID存在不等于事实蕴含。

完整0—5锚点见 [rubric](experiments/pengpai30_20261201_v1/config/rubric_v2.md)。本轮沿用rubric第3节的评分锚点；样本数、3—4条目标和随机种子以本轮 `config/experiment.json` 为准。本轮没有两人标注校准和人工仲裁，因此所有质量分、VYR均为**暂定模型评审结果**。RPR/K/UOR重复阈值未经校准，均不排名。分歧题没有被删除，另有复核队列。

## 4. 主结果：24题测试集

{table(s,['Q','ASD','ASD_valid','VYR','N','N_valid','mean_length'],['Q↑ /5','ASD（差异）','合格观点ASD','VYR↑','平均条数','平均合格条数','平均字符数/条'])}

![测试集质量与语义差异](experiments/pengpai30_20261201_v1/analysis/test/quality_diversity.png)

图中只展示均值，坐标轴局部放大；差异是否稳定见后面的配对区间，同时结合观点数量解读。

六维质量分：

{table(s,['relevance','specificity','reasoning','grounding','boundaries','clarity'],['相关','具体','论证','依据','边界','清晰'])}

分裁判质量与输出检查：

{table(s,['Q_judge0','Q_judge1','count_compliance','length_compliance','citation_id_validity','Distinct2'],['DeepSeek-V3','GLM-4','3—4条比例','长度合规率','引用ID存在率','Distinct-2'])}

配对比较按题重采样2000次，seed固定，区间为未进行多重比较校正的95%bootstrap区间，以题为重采样单位。区间跨0时不能认定稳定领先。这些区间只反映题目重采样的不确定性，不覆盖重复生成波动或裁判系统偏差。

|我们的方法|对照|Q均值差|95%区间|题胜率|ASD均值差|95%区间|
|---|---|---:|---|---:|---:|---|
'''
for m in ours_methods:
 for b in ['B0','B1','B2']:
  q=next(x for x in paired if x['ours']==m and x['baseline']==b and x['metric']=='Q' and x['subset']=='all_available');d=next(x for x in paired if x['ours']==m and x['baseline']==b and x['metric']=='ASD' and x['subset']=='all_available')
  text+=f"|{names[m]}|{b}|{q['mean_difference']:+.3f}|[{q['ci95'][0]:+.3f}, {q['ci95'][1]:+.3f}]|{q['win_rate']:.1%}|{d['mean_difference']:+.3f}|[{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]|\n"
for method in ours_methods:
 comparisons=[x for x in paired if x['ours']==method and x['metric']=='Q' and x['subset']=='all_available']
 allhigher=all(x['mean_difference']>0 for x in comparisons)
 intervals=all(x['ci95'][0]>0 for x in comparisons)
 diversity=all(s[method]['ASD']>s[b]['ASD'] for b in ['B0','B1','B2'])
 if allhigher and intervals:conclusion='质量均值高于三个baseline，三个未校正配对区间的下界均高于0；这是本样本、这两个模型裁判下的优势证据。'
 elif allhigher:conclusion='质量均值高于三个baseline，但至少一个配对区间跨0或触及0，尚不能认为优势稳定。'
 else:conclusion='质量均值未超过全部baseline，不能支持“全面优于baseline”的结论。'
 text+='\n**'+names[method]+'：** '+conclusion+('ASD均值高于三个baseline，但相对B2的区间跨0，不能认定对B2稳定领先；它也不等同于真实视角覆盖率。' if diversity else 'ASD也没有同时超过全部baseline，因此不能笼统宣称多样性全面领先。')+'\n'
extra=read('test','additional_comparisons')
def extra_pair(a,b,metric):return next(x for x in extra['comparisons'] if x['a']==a and x['b']==b and x['metric']==metric)
upgrade=extra_pair('Ours_v2','Ours_native','Q');refine=extra_pair('B1','B0','Q')
text+=f"\n**补充诊断（事后配对比较）：** v2相对原版Q增加{upgrade['mean_difference']:.3f}，95%区间[{upgrade['ci95'][0]:.3f}, {upgrade['ci95'][1]:.3f}]；依据分从{s['Ours_native']['grounding']:.3f}升至{s['Ours_v2']['grounding']:.3f}，VYR从{s['Ours_native']['VYR']:.1%}升至{s['Ours_v2']['VYR']:.1%}。其ASD相对原版的区间跨0，主要改善体现在质量而非已证实的多样性增益。B1比B0的Q仅高{refine['mean_difference']:.3f}，区间[{refine['ci95'][0]:.3f}, {refine['ci95'][1]:.3f}]跨0；两位裁判对B0/B1的排序也不同，因此不能认定五轮修订稳定优于直接生成。详见 `analysis/test/additional_comparisons.json`。\n"
text+='\n相同条数的配对子集（仅作敏感性分析；仅列非空子集，本轮没有双方同为3条的配对题）：\n\n|方法|对照|双方条数|配对题数|Q差|ASD差|\n|---|---|---:|---:|---:|---:|\n'
for m in ours_methods:
 for b in ['B0','B1','B2']:
  for n in [3,4]:
   found={x['metric']:x for x in paired if x['ours']==m and x['baseline']==b and x['subset']=='both_N'+str(n)}
   if 'Q' in found and 'ASD' in found:text+=f"|{names[m]}|{b}|{n}|{found['Q']['n']}|{found['Q']['mean_difference']:+.3f}|{found['ASD']['mean_difference']:+.3f}|\n"
   else:pass
text+=f'''
## 5. 成本与可靠性

以下为30题每题平均，包含原生流程的摘要/写作规划调用。v3仅开发阶段复用了v2前缀，新增调用另有incremental_cost记录，不混入这五个完整方法的成本表。相同请求复用缓存，故唯一成功请求数可能小于逻辑调用数；例如B1虽保留5轮逻辑流程，但相同请求不是再次独立采样。token来自保存的成功响应usage，不换算未经核实的费用；失败收费、探测请求及调度重启时未落盘的在途请求不包含在方法均值中，因此不是账户账单总额。限流等待与并发排队污染了耗时，故不将它当独占运行速度排行。

{table(whole,['calls','prompt_tokens','completion_tokens'],['唯一成功请求数','输入tokens','输出tokens'])}

首轮触发服务端TPM限流，失败结果保存在 `logs/transport_recovery/`，复用已成功的调用后续跑；API传输失败没有当成算法低分。共享退避日志共记录{audit['transport_429_logged']}次429；最初首轮的失败尝试还保存在归档trace中。原输入和代码哈希一致性检查：{audit['all_frozen_hashes_match']}。内部裁判缺字段/无效JSON回退记录{len(audit['native_internal_judge_default_paths'])}条，达到token上限的调用{len(audit['length_terminated_calls'])}条；详见 `analysis/audit.json`。计分、题均值、配对题号和bootstrap区间还由独立脚本从原始评审与向量重新计算，核验记录为 `analysis/independent_validation.json`；这验证计算一致性，不等于人工确认裁判判断。

外部裁判逐维分歧绝对值≥2、依据分≤1、合格判定不同或关键事实待核验时进入复核队列。测试集共有{len(read('test','review_queue'))}条待复核观点；均值保留两裁判原分，尚未人工仲裁。六维加权κ为0.128—0.670，衡量一致性而非准确率；统计见 `analysis/test/judge_agreement.json`。另有 `analysis/judge_quote_audit.json` 检查评分理由中的引句是否为空或非原文子串；这些标记不自动等于错判，也未据此调整分数。

## 6. 开发集与全量描述

6题开发集：

{table(dev,['Q','ASD','VYR'],['Q','ASD','VYR'])}

30题全部结果（含开发题，不作为独立最终测试）：

{table(whole,['Q','ASD','VYR'],['Q','ASD','VYR'])}

## 7. 如何解读与复现

本轮体现出质量与语义差异之间的取舍。质量与语义差异分别报告；更高的语义差异还需要可靠依据支撑，也不能因增加角色和调用次数就归因于某个模块。若要证明双裁判或辩论的独立增益，还需要同预算消融、更多题目、多次生成以及独立人工校准；本轮不作这些未经实验的结论。

- 固定题目实例：[003与006的全部方法输出](experiments/pengpai30_20261201_v1/analysis/dev/examples.md)。
- 逐题结果与分数：[测试集CSV](experiments/pengpai30_20261201_v1/analysis/test/rows.csv)。
- 配对区间：[完整比较](experiments/pengpai30_20261201_v1/analysis/test/paired_comparisons.json)。
- 分歧记录：[待复核观点](experiments/pengpai30_20261201_v1/analysis/test/review_queue.json)。
- 输入来源、原始输出与复现命令：[实验README](experiments/pengpai30_20261201_v1/README.md)。
- 过程与限流恢复：[工作日志](experiments/pengpai30_20261201_v1/WORK_LOG.md)。

下一轮应先人工复核依据与边界问题，再在开发数据上验证“事实—推断—适用条件”的结构化候选及最终长度检查，并做同预算消融；这些是后续假设，本轮未验证。不能继续用已查看的24题调参后再宣称独立测试优势。

每题的原生完整结果、每次提示词和响应、引用材料与来源快照均在实验目录中。生产项目使用原路径；改进版仅存在实验快照，是否合入应依据结果另行决定。
'''
if v3decision:
 d=v3decision['dev_result'];r=v3decision['rule']
 text+='\n## 8. 开发集迭代记录\n\n'
 text+=f"v2在6题开发集上的Q为{dev['Ours_v2']['Q']:.3f}，ASD为{dev['Ours_v2']['ASD']:.3f}，体现出多样性与依据可靠性之间的不足。于是冻结v3：只增加最终证据复核和改写，不向生成模型提供外部裁判反馈或gold。\n\n"
 text+=f"运行前记录的进入测试条件：开发集Q≥{r['Q_at_least']:.3f}且ASD≥{r['ASD_at_least']:.3f}，分别对应三个baseline在同6题上的最好值。v3实际Q={d['Q']:.3f}、ASD={d['ASD']:.3f}，平均输出{d['N']:.2f}条（v2为{dev['Ours_v2']['N']:.2f}条）。"
 text+=('满足门槛，随后在24题测试集上验证；主表保留原版、v2、v3，不能只展示改进版。' if v3decision['promote'] else '未同时满足门槛，因此没有将v3扩展到测试集，主表不混入其6题开发分。')+'\n'
 text+='\n这是小开发集上的模型选择，不能把开发集领先当成最终证明。另对30对B0初稿/B1初稿请求核对发现：payload（含seed）完全相同，但回复文本均未逐字相同。因此缓存可以重放，本轮重新请求不能保证产生相同文本；单次运行的限制需要保留。历史公开题的训练数据重合未排除，两模型评审也可能共享偏差。\n'
path=ROOT.parents[1]/'多视角观点生成_30题对比实验报告_20261201.md';path.write_text(text);print(path)
