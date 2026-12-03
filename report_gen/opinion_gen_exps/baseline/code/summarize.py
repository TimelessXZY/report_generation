"""Report only complete repetitions; average repeats within question before inference."""
from pathlib import Path
import json,hashlib,csv
import numpy as np
BASE=Path(__file__).resolve().parents[1];OLD=BASE.parent/'experiments/pengpai30_20261201_v1'
METHODS=['P1','P2','P3','P4','Ours_native','Ours_v2'];DIMS=['relevance','specificity','reasoning','grounding','boundaries','clarity']
def mean_defined(values):
 values=[x for x in values if x is not None]
 return float(np.mean(values)) if values else None
def fmt(value,spec='.3f'):
 return format(value,spec) if value is not None else 'NA'
def main():
 allrows=[];verification=[]
 for i in [1]:
  root=BASE/'runs'/f'natural_r{i}'
  pending=json.loads((root/'analysis/test/pending.json').read_text());assert not pending
  rows=json.loads((root/'analysis/test/rows.json').read_text());assert len(rows)==144
  for row in rows:
   m,q=row['method'],row['id'];g=json.loads((root/'generation'/m/(q+'.json')).read_text())
   if g['status']!='ok' and 'Call failed' in g.get('error',''):raise RuntimeError('Unresolved transport failure; not a quality zero')
   # Independent recomputation directly from both blinded outputs.
   vals=[]
   for j in range(2):
    e=json.loads((root/'evaluation'/f'judge{j}'/m/(q+'.json')).read_text());assert e['status']=='ok' or (not g['opinions'] and e['status']=='empty_generation')
    by={o['prediction_index']:o for o in e['opinions']};ordered=[None]*len(g['opinions'])
    for k,original in enumerate(e['permutation']):ordered[original]=[by[k]['scores'][d] for d in DIMS]
    vals.append(ordered)
   scores=np.array(vals,dtype=float)
   for k,o in enumerate(g['opinions']):
    if not o['claim'].strip() or not o['reasoning'].strip():scores[:,k,:]=0
   qval=float(scores.mean()) if scores.size else 0
   vyr=float((scores.mean(axis=0)[:,:4]>=3).all(axis=1).mean()) if scores.size else 0
   assert abs(row['Q']-qval)<1e-9 and abs(row['VYR']-vyr)<1e-9
   row['repeat']=i;allrows.append(row);verification.append([i,m,q,True])
 ids=sorted(set(x['id'] for x in allrows));metrics=['Q','ASD','VYR','grounding','boundaries','calls','prompt_tokens','completion_tokens','length_compliance']
 macro={m:{} for m in METHODS};question={}
 for m in METHODS:
  for metric in metrics:
   per_repeat=[mean_defined([x.get(metric) for x in allrows if x['method']==m and x['repeat']==i]) for i in [1]]
   macro[m][metric]={'mean':mean_defined(per_repeat),'repeat_sd':None,'repeats':per_repeat,'valid_question_count':sum(x.get(metric) is not None for x in allrows if x['method']==m)}
   for q in ids:question[m,q,metric]=mean_defined([x.get(metric) for x in allrows if x['method']==m and x['id']==q])
 # Event labels currently unavailable: do not claim event-clustered independence.
 pairs=[];rng=np.random.default_rng(20261202)
 for ours in ['Ours_native','Ours_v2']:
  for other in ['P1','P2','P3','P4']:
   for metric in ['Q','ASD','VYR']:
    paired_ids=[q for q in ids if question[ours,q,metric] is not None and question[other,q,metric] is not None]
    if not paired_ids:continue
    diff=np.array([question[ours,q,metric]-question[other,q,metric] for q in paired_ids]);boot=diff[rng.integers(0,len(diff),size=(2000,len(diff)))].mean(axis=1)
    pairs.append({'ours':ours,'baseline':other,'metric':metric,'difference':float(diff.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist(),'n_questions':len(paired_ids),'ids':paired_ids,'repeats_per_question':1})
 out=BASE/'results';out.mkdir(exist_ok=True)
 for name,obj in [('summary',macro),('paired',pairs),('independent_quality_validation',verification),('rows',allrows)]: (out/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
 lines=['# 公开baseline补充实验报告','','本轮沿用30题、6题开发＋24题描述性比较，每方法仅生成1次。原24题结果此前已查看，不能作为新的独立测试。各方法统一使用Qwen2.5-72B-Instruct及相同材料；Q/VYR来自DeepSeek-V3和GLM-4-32B双模型评审，未经人工校准。','','|方法|Q均值 /5|ASD均值|VYR|平均调用数|平均输入token|平均输出token|','|---|---:|---:|---:|---:|---:|---:|']
 lines[4:4]=['## 方法名称与具体含义', '', '以下均为统一使用Qwen2.5-72B-Instruct的中文观点任务适配版，不是原论文数值复现。', '', '|编号|方法名称|本轮具体流程|', '|---|---|---|', '|P1|Voting / Best-of-5（多候选选优）|独立生成5份完整观点集，再由内部裁判选择最好的一份并原样返回；不辩论、不合并。|', '|P2|Hetero-MAD（异质角色多智能体辩论）|从公开实现的7种专业角色中随机抽取5种，各自生成完整观点集；互看其他角色的答案，进行2轮同步修订，最后选出一份完整答案。|', '|P3|Creative-MAD（认知视角多智能体辩论）|使用分析、情感、批判、类比、实践5种思考方式；进行2轮修订，每轮只参考语义距离最远的2个同伴，最后选出一份完整答案。中文同伴选择使用BGE替代原MiniLM。|', '|P4|SuperWriter-Agent（任务适配版）|先进行任务设计和2轮检查/修订，再生成、检查、修订大纲；逐条规划与写作，最后逐条审查和修改。不使用SuperWriter-LM或DPO训练。|', '|Ours_native|我们的项目原版|话题角色构建与互补选角→提出观点→2轮质询与修订→内部双裁判→payoff筛选、去重。|', '|Ours_v2|我们的实验优化版|保留原版流程，调整公共政策角色、完整材料可见性、标题与引用修订，以及证据导向的payoff；与生产原版分开评估。|', '', 'P1、P2是[Creative-MAD公开框架](https://github.com/DA2I2-SLM/Creative-MAD)中的对照方法，P3是该框架的认知视角方法；P4依据[SuperWriter官方中文agent](https://github.com/mozhu621/SuperWriter/blob/main/Agent/Super_write_agent_cn.py)的流程适配。实现见[adapters.py](../code/adapters.py)，固定版本见[upstream.json](../config/upstream.json)。', '', '## Judger模型与评分职责', '', '|用途|实际使用的模型|作用|', '|---|---|---|', '|外部评测裁判1|DeepSeek-V3，模型ID：`deepseek-ai/DeepSeek-V3`|对所有方法的最终观点按同一rubric独立评分。|', '|外部评测裁判2|GLM-4-32B-0414，模型ID：`THUDM/GLM-4-32B-0414`|同上；与裁判1的评分共同计算报告中的Q和VYR。|', '|我们方法的内部双裁判|Qwen2.5-72B-Instruct，模型ID：`Qwen/Qwen2.5-72B-Instruct`|同一模型分别使用支持、质疑两种提示视角，参与观点核验与筛选；不是两个不同模型，也不充当本报告的外部评测分数。|', '|P1/P2/P3的内部选优裁判|`Qwen/Qwen2.5-72B-Instruct`|选择候选答案；不使用外部裁判的分数来选优。P4的规划审查和修改也使用同一Qwen底座。|', '', '外部裁判的temperature均为0，不见方法名称、角色标签、内部评分或参考答案。Q按相关性、具体性、论证、依据、边界、清晰度六维评分，平均两位裁判结果后按题汇总；VYR根据其中相关性、具体性、论证、依据四维的平均裁判分均≥3计算。评分尚未经过人工校准。ASD使用BGE-large-zh-v1.5向量计算，**不是LLM裁判评分**。模型配置见[experiment.json](../runs/natural_r1/config/experiment.json)，评分实现见[evaluate.py](../code/evaluate.py)。', '', '## 实验结果', '']
 for m in METHODS:
  s=macro[m];lines.append(f'|{m}|{s["Q"]["mean"]:.3f}|{fmt(s["ASD"]["mean"])}|{s["VYR"]["mean"]:.1%}|{s["calls"]["mean"]:.1f}|{s["prompt_tokens"]["mean"]:.0f}|{s["completion_tokens"]["mean"]:.0f}|')
 lines+=['','|方法|成功生成/24|失败/24|ASD可计算题数|','|---|---:|---:|---:|']
 for m in METHODS:
  rr=[x for x in allrows if x['method']==m]
  lines.append(f'|{m}|{sum(x["status"]=="ok" for x in rr)}|{sum(x["status"]!="ok" for x in rr)}|{macro[m]["ASD"]["valid_question_count"]}|')
 lines+=['','格式或流程失败单独保留：按既定规则，无最终可解析输出的Q/VYR记0，ASD为缺失而非0；ASD均值及配对区间只用可计算题，并保存实际分母。网络故障不记质量0，未解决则不发布最终报告。格式失败反映适配流程可靠性，不能单独据此认定其观点质量更差或我们的方法更优。']
 lines+=['','每题每方法仅生成一次，按题进行配对bootstrap（2000次、未校正多重比较）；不估计重复生成波动。未完成同新闻事件聚类核验，因此区间为按题近似。ASD高仅表示语义差异大，不等于正确、有用或覆盖完整。','', '## 我们的方法相对新增对照的质量差异','','|我们的方法|对照|Q差值|95%配对区间|','|---|---|---:|---|']
 for x in pairs:
  if x['metric']=='Q':lines.append(f'|{x["ours"]}|{x["baseline"]}|{x["difference"]:+.3f}|[{x["ci95"][0]:+.3f}, {x["ci95"][1]:+.3f}]|')
 for ours in ['Ours_native','Ours_v2']:
  n=sum(macro[ours]['Q']['mean']>macro[m]['Q']['mean'] for m in METHODS[:4]);lines+=['',f'{ours}质量均值高于新增对照中的{n}/4种；这只是均值比较，稳定性需结合上表区间。']
 lines+=['','## 范围与复现','','自然配置调用预算不相等；本批没有严格等token比较、新题验证或人工仲裁。历史B0/B1/B2只有一次结果，见[旧汇总](../../experiments/方法实现与实验结果汇总.md)，作为历史单次结果另列参考。完整流程与差异见[复现说明](../README.md)。逐题分数、所有原始请求、内部选优、失败及token记录保存在runs/。保存的token用量不是包含所有异常在途请求的账单总额。','', 'P1/P2/P3直接使用固定公开类方法并替换任务/网络接口；P3用中文BGE替代原MiniLM。P4是依据官方流程的短观点适配重实现，不是原长文配置。没有按本轮结果修改或弱化baseline。']
 from final_display_table import add_final_table
 (out/'公开baseline补充实验报告.md').write_text(add_final_table('\n'.join(lines)+'\n'))
 print('REPORT_COMPLETE',out/'公开baseline补充实验报告.md')
if __name__=='__main__':main()
