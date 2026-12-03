"""Report only complete repetitions; average repeats within question before inference."""
from pathlib import Path
import json,hashlib,csv
import numpy as np
BASE=Path(__file__).resolve().parents[1];OLD=BASE.parent/'experiments/pengpai30_20261201_v1'
METHODS=['P1','P2','P3','P4','Ours_native','Ours_v2'];DIMS=['relevance','specificity','reasoning','grounding','boundaries','clarity']
def main():
 allrows=[];verification=[]
 for i in range(1,4):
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
   per_repeat=[np.mean([x[metric] for x in allrows if x['method']==m and x['repeat']==i]) for i in range(1,4)]
   macro[m][metric]={'mean':float(np.mean(per_repeat)),'repeat_sd':float(np.std(per_repeat,ddof=1)),'repeats':list(map(float,per_repeat))}
   for q in ids:question[m,q,metric]=float(np.mean([x[metric] for x in allrows if x['method']==m and x['id']==q]))
 # Event labels currently unavailable: do not claim event-clustered independence.
 pairs=[];rng=np.random.default_rng(20261202)
 for ours in ['Ours_native','Ours_v2']:
  for other in ['P1','P2','P3','P4']:
   for metric in ['Q','ASD','VYR']:
    diff=np.array([question[ours,q,metric]-question[other,q,metric] for q in ids]);boot=diff[rng.integers(0,len(diff),size=(2000,len(diff)))].mean(axis=1)
    pairs.append({'ours':ours,'baseline':other,'metric':metric,'difference':float(diff.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist(),'n_questions':len(ids),'repeats_per_question':3})
 out=BASE/'results';out.mkdir(exist_ok=True)
 for name,obj in [('summary',macro),('paired',pairs),('independent_quality_validation',verification),('rows',allrows)]: (out/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
 lines=['# 公开baseline补充实验报告','','本轮沿用30题、6题开发＋24题描述性比较，每方法独立生成3次。原24题结果此前已查看，不能作为新的独立测试。各方法统一使用Qwen2.5-72B-Instruct及相同材料；Q/VYR来自DeepSeek-V3和GLM-4-32B双模型评审，未经人工校准。','','|方法|Q均值 /5|Q三次运行标准差|ASD均值|VYR|平均调用数|平均输入token|平均输出token|','|---|---:|---:|---:|---:|---:|---:|---:|']
 for m in METHODS:
  s=macro[m];lines.append(f'|{m}|{s["Q"]["mean"]:.3f}|{s["Q"]["repeat_sd"]:.3f}|{s["ASD"]["mean"]:.3f}|{s["VYR"]["mean"]:.1%}|{s["calls"]["mean"]:.1f}|{s["prompt_tokens"]["mean"]:.0f}|{s["completion_tokens"]["mean"]:.0f}|')
 lines+=['','先在同一题内平均3次结果，再按题进行配对bootstrap（2000次、未校正多重比较）。三次运行标准差只描述这三次波动，不代表充分估计模型随机性。未完成同新闻事件聚类核验，因此区间为按题近似。ASD高仅表示语义差异大，不等于正确、有用或覆盖完整。','', '## 我们的方法相对新增对照的质量差异','','|我们的方法|对照|Q差值|95%配对区间|','|---|---|---:|---|']
 for x in pairs:
  if x['metric']=='Q':lines.append(f'|{x["ours"]}|{x["baseline"]}|{x["difference"]:+.3f}|[{x["ci95"][0]:+.3f}, {x["ci95"][1]:+.3f}]|')
 for ours in ['Ours_native','Ours_v2']:
  n=sum(macro[ours]['Q']['mean']>macro[m]['Q']['mean'] for m in METHODS[:4]);lines+=['',f'{ours}质量均值高于新增对照中的{n}/4种；这只是均值比较，稳定性需结合上表区间。']
 lines+=['','## 范围与复现','','自然配置调用预算不相等；本批没有严格等token比较、新题验证或人工仲裁。历史B0/B1/B2只有一次结果，见[旧汇总](../../experiments/方法实现与实验结果汇总.md)，不与本轮三次结果冒充同一重复设计。完整流程与差异见[复现说明](../README.md)。逐题分数、所有原始请求、内部选优、失败及token记录保存在runs/。保存的token用量不是包含所有异常在途请求的账单总额。','', 'P1/P2/P3直接使用固定公开类方法并替换任务/网络接口；P3用中文BGE替代原MiniLM。P4是依据官方流程的短观点适配重实现，不是原长文配置。没有按本轮结果修改或弱化baseline。']
 (out/'公开baseline补充实验报告.md').write_text('\n'.join(lines)+'\n')
 print('REPORT_COMPLETE',out/'公开baseline补充实验报告.md')
if __name__=='__main__':main()
