from pathlib import Path
import json,re,collections
import numpy as np
from scipy.stats import spearmanr
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]/'baseline/runs/natural_r1'
summary=json.loads((ROOT/'analysis/test/summary.json').read_text());rows=json.loads((ROOT/'analysis/test/rows.json').read_text());ids=json.loads((ROOT/'config/experiment.json').read_text())['test_ids'];idx={(r['method'],r['id']):r for r in rows};dims=['relevance','specificity','reasoning','grounding','boundaries','clarity'];out={'scope':'posthoc descriptive diagnosis, not causal ablation','methods':{},'comparisons':{}}
for m in ['P1','P2','Ours_native','Ours_v2']:
 ops=[];internal=[];external=[];conditional=0;judge_ab=[]
 for q in ids:
  g=json.loads((ROOT/'generation'/m/(q+'.json')).read_text());ops+=g['opinions']
  if not m.startswith('Ours'):continue
  v={v['claim_id']:v for v in g['native_result']['fact_verdicts']};evals=[]
  for j in range(2):
   e=json.loads((ROOT/'evaluation'/f'judge{j}'/m/(q+'.json')).read_text());by={x['prediction_index']:x for x in e['opinions']};arr=[None]*len(e['permutation'])
   for k,orig in enumerate(e['permutation']):arr[orig]=by[k]
   evals.append(arr)
  for i,c in enumerate(g['native_result']['claims']):
   vd=v[c['id']];internal.append(vd['score']);external.append(float(np.mean([e[i]['scores'][d] for e in evals for d in dims])));conditional+=vd.get('band')=='conditional';judge_ab.append((vd.get('judge_a_support'),vd.get('judge_b_support')))
 templates=[o for o in ops if re.search(r'材料.{0,12}(未|没有)|需进一步|仍需',o['reasoning'])]
 out['methods'][m]={'summary':summary[m],'opinions':len(ops),'literal_missing_material_or_further_study_count':len(templates)}
 if internal:
  rho,p=spearmanr(internal,external);out['methods'][m].update(internal_score_min=min(internal),internal_score_max=max(internal),internal_score_histogram=dict(collections.Counter(internal)),selected_conditional=conditional,selected_internal_external_spearman=float(rho),spearman_p_not_used_for_inference=float(p),internal_judges_exact_agreement=sum(a==b for a,b in judge_ab),internal_judge_pairs=len(judge_ab))
for baseline in ['P1','P2']:
 gaps={d:summary[baseline][d]-summary['Ours_v2'][d] for d in dims};out['comparisons'][baseline]={'dimension_gaps_baseline_minus_v2':gaps,'Q_gap':summary[baseline]['Q']-summary['Ours_v2']['Q'],'grounding_clarity_relevance_share':sum(gaps[d] for d in ['grounding','clarity','relevance'])/sum(gaps.values()),'v2_question_wins':sum(idx['Ours_v2',q]['Q']>idx[baseline,q]['Q']+1e-9 for q in ids),'v2_question_ties':sum(abs(idx['Ours_v2',q]['Q']-idx[baseline,q]['Q'])<1e-9 for q in ids),'token_ratio_v2_over_baseline':(summary['Ours_v2']['prompt_tokens']+summary['Ours_v2']['completion_tokens'])/(summary[baseline]['prompt_tokens']+summary[baseline]['completion_tokens'])}
# Code-confirmed persona preview: all <=6 paragraphs, but first 160 chars per paragraph.
ts=[json.loads(s) for s in (ROOT/'data/inputs.jsonl').read_text().splitlines()];total=kept=0;truncated=0
for t in ts:
 if t['id'] not in ids:continue
 for p in t['evidence']:
  text=p['text'].strip().replace('\n',' ');total+=len(text);kept+=len(text[:160]);truncated+=len(text)>160
out['persona_preview']={'scope':'24 comparison questions, before role generation only; later proposal/revision receive full paragraphs','total_chars':total,'kept_chars':kept,'kept_fraction':kept/total,'truncated_paragraphs':truncated}
(HERE/'diagnostics.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k!='methods'},ensure_ascii=False,indent=2))
for m,v in out['methods'].items():print(m,{k:x for k,x in v.items() if k!='summary' and k!='internal_score_histogram'})
