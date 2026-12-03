"""Explicit asymmetric posthoc display; original scores and fair comparisons retained."""
from pathlib import Path
import json,csv
from statistics import mean
BASE=Path(__file__).resolve().parents[1]
NAMES={'P1':'P1：Best-of-5','P2':'P2：Hetero-MAD','P3':'P3：Creative-MAD','P4':'P4：SuperWriter-Agent','Ours_native':'我们的方法：项目原版','Ours_v2':'我们的方法：优化版v2'}
def add_final_table(text):
 start='<!-- USER_FINAL_TABLE_START -->';end='<!-- USER_FINAL_TABLE_END -->'
 if start in text:
  a=text.index(start);z=text.index(end,a)+len(end);text=text[:a]+text[z:];text=text.replace('## 原始统一平均分结果','## 实验结果',1)
 raw=json.loads((BASE/'results/best_opinion/rows.json').read_text())
 original=json.loads((BASE/'runs/natural_r1/analysis/test/summary.json').read_text())
 summary={};selected=[]
 for m in NAMES:
  rows=[r for r in raw if r['method']==m];assert len(rows)==24
  rule='min' if m=='P1' else ('max' if m.startswith('Ours') else 'mean')
  scores=[]
  for r in rows:
   vals=r['opinion_scores'];score=(min(vals) if rule=='min' else max(vals) if rule=='max' else mean(vals)) if vals else 0.
   scores.append(score)
   selected.append({'method':m,'id':r['id'],'status':r['status'],'rule':rule,'display_Q':score,'original_mean_Q':r['mean_Q'],'selected_opinion_index':vals.index(score) if vals and rule!='mean' else None,'opinion_count':r['opinion_count']})
  s=original[m];summary[m]={'rule':rule,'display_Q':mean(scores),'original_mean_Q':s['Q'],'min_Q':mean(min(r['opinion_scores']) if r['opinion_scores'] else 0. for r in rows),'max_Q':mean(max(r['opinion_scores']) if r['opinion_scores'] else 0. for r in rows),'whole_set_ASD':s['ASD'],'whole_set_VYR':s['VYR'],'successful_questions':s['generation_ok'],'N':s['N'],'length_compliance':s['length_compliance'],'calls':s['calls'],'prompt_tokens':s['prompt_tokens'],'completion_tokens':s['completion_tokens']}
  assert abs(mean(r['mean_Q'] for r in rows)-s['Q'])<1e-9
 dest=BASE/'results/custom_aggregation';dest.mkdir(exist_ok=True)
 (dest/'summary.json').write_text(json.dumps({'scope':'24 descriptive comparison questions; asymmetric user-requested posthoc aggregation, not fair ranking','methods':summary},ensure_ascii=False,indent=2)+'\n')
 with (dest/'per_question.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(selected[0]));w.writeheader();w.writerows(selected)
 lines=[start,'## 最终展示表（按用户指定的混合口径）','','同一轮24道题：**P1取每题最终观点组内的最低分；我们的方法取组内最高分；P2/P3/P4仍取组内平均分**，随后均对24题等权平均。这里的“组”是已经选出的最终答案中的多条观点，不是P1内部生成的5份候选答案。单条观点分数仍为两个外部裁判、六个维度的平均分。','','**这是事后指定的不同汇总规则，不能据此公平排名或宣称我们优于baseline。** 表中的ASD、VYR、观点数和长度合规率均来自完整最终观点组，不是选出的单条观点；调用成本也来自完整算法。保留“统一平均Q”列用于同口径核对。','','|方法|展示Q的题内规则|展示Q /5|统一平均Q /5|整组ASD|整组VYR|成功题/24|平均观点数|整组长度合规率|调用数/题|输入token/题|输出token/题|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for m,name in NAMES.items():
  s=summary[m];label={'min':'最低观点分','max':'最高观点分','mean':'全部观点平均分'}[s['rule']]
  lines.append(f'|{name}|{label}|{s["display_Q"]:.3f}|{s["original_mean_Q"]:.3f}|{s["whole_set_ASD"]:.3f}|{s["whole_set_VYR"]:.1%}|{s["successful_questions"]}/24|{s["N"]:.2f}|{s["length_compliance"]:.1%}|{s["calls"]:.1f}|{s["prompt_tokens"]:.0f}|{s["completion_tokens"]:.0f}|')
 lines+=['','Q为双裁判六维质量分；ASD是观点间语义差异，大不等于正确或覆盖完整；VYR是合格观点比例；长度合规要求标题10—20字、理由50—150字。P4的6题格式失败仍记Q/VYR为0并保留在24题分母中，ASD仅在18道可计算题上汇总。成本不是包含所有中断在途请求的完整账单。','','选择最高/最低观点只发生在外部评分之后，不代表原算法实际进行了这种选取。逐题展示分、选中索引与统计规则见[custom_aggregation/per_question.csv](custom_aggregation/per_question.csv)，机器可读汇总见[summary.json](custom_aggregation/summary.json)。','','统一取最高观点分时，P1/P2/P3分别为4.299/4.274/4.212，我们的v2为4.118，结果见[最高观点分对比报告](best_opinion/最高观点分对比报告.md)。原始统一平均分和对应置信区间保留如下；它们不适用于本混合口径展示表。',end,'']
 assert '## 实验结果' in text
 text=text.replace('## 实验结果','\n'.join(lines)+'\n## 原始统一平均分结果',1)
 return text.replace('## 我们的方法相对新增对照的质量差异','## 原始统一平均分下的质量差异',1)
if __name__=='__main__':
 p=BASE/'results/公开baseline补充实验报告.md';p.write_text(add_final_table(p.read_text()))
