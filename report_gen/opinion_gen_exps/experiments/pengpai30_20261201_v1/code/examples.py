"""Predetermined development examples; no selection by score or winning method."""
import json
from common import ROOT,readl
methods=['Ours_native','B0','B1','B2','Ours_v2','Ours_v3'];dims=['relevance','specificity','reasoning','grounding','boundaries','clarity'];tasks={x['id']:x for x in readl(ROOT/'data/inputs.jsonl')}
lines=['# 固定开发题实例','', '固定展示003（养犬治理）、006（人脸识别）的全部观点，不按得分或胜负挑例子。六维分顺序为相关、具体、论证、依据、边界、清晰；分数为两位外部裁判均值，仍待人工复核。','']
for q in ['PP-OP-003','PP-OP-006']:
 lines+=['## '+q,'',tasks[q]['question'],'']
 for m in methods:
  f=ROOT/'generation'/m/(q+'.json')
  if not f.exists():continue
  g=json.loads(f.read_text());judged=[]
  for j in range(2):
   f=ROOT/'evaluation'/f'judge{j}'/m/(q+'.json')
   if not f.exists():continue
   e=json.loads(f.read_text())
   if e['status']!='ok':continue
   judged.append({e['permutation'][x['prediction_index']]:x for x in e['opinions']})
  lines+=['### '+m,'']
  for k,o in enumerate(g['opinions']):
   lines+=['**'+o['claim']+'**','',o['reasoning'],'','引用：'+', '.join(o['evidence_ids'])]
   if len(judged)==2:lines+=['六维均分：'+', '.join(str(sum(j[k]['scores'][d] for j in judged)/2) for d in dims)]
   lines+=['']
(ROOT/'analysis/dev/examples.md').write_text('\n'.join(lines)+'\n')
