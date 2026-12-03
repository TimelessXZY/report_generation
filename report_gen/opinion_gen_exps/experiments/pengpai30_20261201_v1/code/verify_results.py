"""Independent arithmetic check from saved judgments/vectors; no analysis helper reuse."""
import collections,hashlib,itertools,json,math,unicodedata
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];cfg=json.loads((ROOT/'config/experiment.json').read_text());cache=json.loads((ROOT/'analysis/embedding_cache.json').read_text());dims=['relevance','specificity','reasoning','grounding','boundaries','clarity']
def load(p):return json.loads(p.read_text())
def key(s):return hashlib.sha256(json.dumps(s,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
def semantic(ops):
 if any(not o['claim'].strip() or not o['reasoning'].strip() for o in ops):return None
 pairs=[]
 for x,y in itertools.combinations(ops,2):
  vx=cache[key((x['claim']+'\n'+x['reasoning']).strip())];vy=cache[key((y['claim']+'\n'+y['reasoning']).strip())];cos=max(-1,min(1,math.fsum(a*b for a,b in zip(vx,vy))));pairs.append((1-cos)/2)
 return math.fsum(pairs)/len(pairs) if pairs else 0.
def eq(x,y):
 if x is None or y is None:assert x is None and y is None,(x,y)
 else:assert abs(x-y)<1e-8,(x,y)
import argparse
parser=argparse.ArgumentParser();parser.add_argument('--splits',nargs='+',choices=['dev','test','all'],default=['dev','test','all']);args=parser.parse_args()
checks=[]
for split in args.splits:
 rows=load(ROOT/'analysis'/split/'rows.json');summary=load(ROOT/'analysis'/split/'summary.json');ids=cfg['dataset_ids'] if split=='all' else cfg[split+'_ids'];assert not load(ROOT/'analysis'/split/'pending.json')
 assert len(rows)==len(summary)*len(ids);assert len({(r['method'],r['id']) for r in rows})==len(rows)
 for r in rows:
  g=load(ROOT/'generation'/r['method']/(r['id']+'.json'));ops=g['opinions'];assert r['N']==len(ops)
  if g['status']!='ok':assert r['Q']==0;continue
  eq(r['ASD'],semantic(ops));scoremaps=[]
  for j in range(2):
   packet=load(ROOT/'evaluation'/f'judge{j}'/r['method']/(r['id']+'.json'));mapped={}
   for v in packet.get('opinions',[]):mapped[packet['permutation'][v['prediction_index']]]=v['scores']
   scoremaps.append(mapped)
  means=[];passing=[]
  for i,o in enumerate(ops):
   scores={d:(scoremaps[0][i][d]+scoremaps[1][i][d])/2 for d in dims}
   if not o['claim'].strip() or not o['reasoning'].strip():scores=dict.fromkeys(dims,0)
   means.append(math.fsum(scores.values())/6)
   if all(scores[d]>=3 for d in dims[:4]):passing.append(o)
  eq(r['Q'],math.fsum(means)/len(means) if means else 0);eq(r['VYR'],len(passing)/len(ops) if ops else 0);eq(r['ASD_valid'],semantic(passing));assert r['N_valid']==len(passing)
  length_ok=[(10<=sum(not c.isspace() for c in o['claim'])<=20) and (50<=sum(not c.isspace() for c in o['reasoning'])<=150) for o in ops]
  eq(r['length_compliance'],sum(length_ok)/len(ops) if ops else 0)
  counts=collections.Counter()
  for o in ops:
   chars=[c for c in unicodedata.normalize('NFKC',o['claim']+o['reasoning']).lower() if c.isalnum()];counts.update(zip(chars,chars[1:]))
  eq(r['Distinct2'],len(counts)/counts.total() if counts else 0)
 for m,s in summary.items():
  selected=[r for r in rows if r['method']==m];assert {r['id'] for r in selected}==set(ids)
  for metric in ['Q','ASD','VYR','N','N_valid','mean_length','length_compliance','Distinct2','citation_id_validity','calls','prompt_tokens','completion_tokens']:
   vals=[r[metric] for r in selected if r.get(metric) is not None];eq(s[metric],math.fsum(vals)/len(vals) if vals else None)
 index={(r['method'],r['id']):r for r in rows};rng=np.random.default_rng(cfg['seed']);comparisons=load(ROOT/'analysis'/split/'paired_comparisons.json')
 for c in comparisons:
  eligible=[];delta=[]
  for q in ids:
   x=index[c['ours'],q];y=index[c['baseline'],q]
   if x.get(c['metric']) is None or y.get(c['metric']) is None:continue
   if c['subset'].startswith('both_N') and (x['N']!=int(c['subset'][-1]) or y['N']!=int(c['subset'][-1])):continue
   eligible.append(q);delta.append(x[c['metric']]-y[c['metric']])
  assert c['ids']==eligible and c['n']==len(delta);eq(c['mean_difference'],math.fsum(delta)/len(delta))
  indices=rng.integers(0,len(delta),size=(cfg['bootstrap_replicates'],len(delta)));means=np.asarray(delta)[indices].mean(axis=1);bounds=np.quantile(means,[.025,.975]);eq(c['ci95'][0],float(bounds[0]));eq(c['ci95'][1],float(bounds[1]))
 checks.append({'split':split,'question_method_rows':len(rows),'paired_comparisons':len(comparisons),'status':'passed'})
assert not set(cfg['dev_ids'])&set(cfg['test_ids']);assert set(cfg['dev_ids'])|set(cfg['test_ids'])==set(cfg['dataset_ids'])
result={'status':'passed','scope':'Independent arithmetic checks of all reported question rows, macro means, pairing/denominators, and bootstrap intervals; does not validate the LLM judges as ground truth','checks':checks}
(ROOT/'analysis/independent_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False))
