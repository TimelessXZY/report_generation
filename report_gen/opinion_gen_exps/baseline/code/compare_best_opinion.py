"""Posthoc best-final-opinion aggregation; no model calls or source-score edits."""
from pathlib import Path
import json,csv,hashlib
import numpy as np
BASE=Path(__file__).resolve().parents[1];RUN=BASE/'runs/natural_r1';OUT=BASE/'results/best_opinion';OUT.mkdir(exist_ok=True)
METHODS=['P1','P2','P3','P4','Ours_native','Ours_v2']
NAMES={'P1':'P1 Best-of-5','P2':'P2 Hetero-MAD','P3':'P3 Creative-MAD','P4':'P4 SuperWriter','Ours_native':'我们的原版','Ours_v2':'我们的v2'}
DIMS=['relevance','specificity','reasoning','grounding','boundaries','clarity'];cfg=json.loads((RUN/'config/experiment.json').read_text());ids=cfg['test_ids'];old={(r['method'],r['id']):r for r in json.loads((RUN/'analysis/test/rows.json').read_text())};rows=[];hashes={}
def read(p):
 data=p.read_bytes();hashes[str(p.relative_to(BASE))]=hashlib.sha256(data).hexdigest();return json.loads(data)
for m in METHODS:
 for q in ids:
  g=read(RUN/'generation'/m/(q+'.json'));ops=g['opinions'];row={'method':m,'id':q,'status':g['status'],'opinion_count':len(ops)}
  if not ops:
   assert g['status']=='failed' and g.get('error','').startswith('JSONDecodeError'),(m,q,g.get('error'))
   row.update(mean_Q=0.,best_Q=0.,best_index=None,best_claim=None,opinion_scores=[],failure_policy='Original JSON-format failure: zero, retained in denominator')
  else:
   assert g['status']=='ok';scores=[[] for _ in ops]
   for j in range(2):
    e=read(RUN/'evaluation'/f'judge{j}'/m/(q+'.json'));assert e['status']=='ok'
    assert sorted(e['permutation'])==list(range(len(ops)))
    by={x['prediction_index']:x for x in e['opinions']}
    for shuffled,original in enumerate(e['permutation']):
     vals=[by[shuffled]['scores'][d] for d in DIMS];assert all(type(v)==int and 0<=v<=5 for v in vals);scores[original].extend(vals)
   per=[float(np.mean(x)) if ops[i]['claim'].strip() and ops[i]['reasoning'].strip() else 0. for i,x in enumerate(scores)]
   best=max(range(len(per)),key=lambda i:per[i])
   row.update(mean_Q=float(np.mean(per)),best_Q=per[best],best_index=best,best_claim=ops[best]['claim'],opinion_scores=per)
  assert abs(row['mean_Q']-old[m,q]['Q'])<1e-9
  assert row['best_Q']+1e-9>=row['mean_Q']
  rows.append(row)
summary={m:{'n_questions':len(ids),'mean_Q':float(np.mean([r['mean_Q'] for r in rows if r['method']==m])),'best_Q':float(np.mean([r['best_Q'] for r in rows if r['method']==m])),'successful_questions':sum(r['status']=='ok' for r in rows if r['method']==m)} for m in METHODS}
index={(r['method'],r['id']):r for r in rows};pairs=[];rng=np.random.default_rng(20261202)
for ours in ['Ours_native','Ours_v2']:
 for other in METHODS[:4]:
  delta=np.array([index[ours,q]['best_Q']-index[other,q]['best_Q'] for q in ids]);boots=delta[rng.integers(0,len(delta),size=(2000,len(delta)))].mean(axis=1)
  pairs.append({'ours':ours,'baseline':other,'metric':'best_Q','difference':float(delta.mean()),'ci95':np.quantile(boots,[.025,.975]).tolist(),'n':len(ids),'win_questions':int((delta>1e-9).sum()),'tie_questions':int((np.abs(delta)<=1e-9).sum())})
for name,obj in [('rows',rows),('summary',summary),('paired_comparisons',pairs),('source_sha256',hashes)]: (OUT/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
with (OUT/'per_question.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=['method','id','status','opinion_count','mean_Q','best_Q','best_index','best_claim']);w.writeheader();w.writerows({k:r[k] for k in w.fieldnames} for r in rows)
lines=['# 每题最高观点分：事后重统计','','范围：最近一次单轮实验的24道对比题，包含P1—P4及我们的原版/v2。沿用DeepSeek-V3与GLM-4-32B-0414的已有评分，没有重新生成、重新打分或覆盖原报告。','','## 计算口径','','先对每条最终观点的两个裁判、六维评分取平均，得到单条观点Q；再在每题内取最高Q，最后对24题等权平均。最高分只在最终输出中选，不包含内部被淘汰的候选，不取最高裁判分或最高维度分。并列最高分仅为展示选择原顺序第一条，不影响分数。','','这回答的是“每道题输出中最好的一条有多好”，不能代表整组观点的平均质量、覆盖或多样性。利用外部评审事后选出最高观点属于事后选优，不代表原算法实际能挑出这条观点。P3部分题输出5—6条，更多候选可能带来取最大值的优势。','','## 所有方法统一取最高分的比较','','|方法|原口径：题内平均Q|新口径：题内最高Q|变化|','|---|---:|---:|---:|']
for m in METHODS:
 s=summary[m];lines.append(f'|{NAMES[m]}|{s["mean_Q"]:.3f}|{s["best_Q"]:.3f}|{s["best_Q"]-s["mean_Q"]:+.3f}|')
lines+=['','P4的6道格式解析失败仍记0并纳入24题分母，其余方法均成功。不能把格式失败造成的差距直接解释为观点内容质量差距。','','|我们的方法|对照方法（同样取最高）|差值|95%按题配对区间|','|---|---|---:|---|']
for x in pairs:lines.append(f'|{NAMES[x["ours"]]}|{NAMES[x["baseline"]]}|{x["difference"]:+.3f}|[{x["ci95"][0]:+.3f}, {x["ci95"][1]:+.3f}]|')
lines+=['','区间采用按题bootstrap 2000次，未经多重比较校正，亦未按新闻事件聚类。本口径在看过原结果后提出，属于事后探索；不能当作预注册主指标或独立验证。','','## 按用户要求仅将我们改为最高分的展示','','下表保留baseline原来的平均分，仅将我们改为最高分。**口径不一致，只供核对数值，不能据此宣布优于baseline。**','','|方法|所用口径|数值|','|---|---|---:|']
for m in METHODS:
 key='best_Q' if m.startswith('Ours') else 'mean_Q';label='题内最高' if key=='best_Q' else '题内平均';lines.append(f'|{NAMES[m]}|{label}|{summary[m][key]:.3f}|')
lines+=['','逐题最高观点、分数及索引见[per_question.csv](per_question.csv)和[rows.json](rows.json)；原始报告见[公开baseline补充实验报告](../公开baseline补充实验报告.md)。复算脚本：[compare_best_opinion.py](../../code/compare_best_opinion.py)。原均分已从原始双裁判记录独立重算并与原结果逐题一致；模型评分仍未经人工校准。']
(OUT/'最高观点分对比报告.md').write_text('\n'.join(lines)+'\n');print(json.dumps(summary,ensure_ascii=False,indent=2))
