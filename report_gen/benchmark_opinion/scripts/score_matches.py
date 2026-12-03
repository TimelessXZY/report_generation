"""Score externally reviewed binary semantic matches; does not call an LLM.
Input JSONL: {id, predictions:[{perspective,claim,reasoning}],
             matches:[[prediction_index, gold_claim_id], ...]}
indices are zero based. matches may include alternative edges; maximum one-to-one
matching prevents multiple predictions claiming credit for one reference.
"""
import argparse,json
from pathlib import Path
if __package__:
 from .build import ROOT
else:
 from build import ROOT

def maximum_matching(edges,n):
 adj={i:set() for i in range(n)}
 for i,g in edges:adj[i].add(g)
 owners={}
 def visit(i,seen):
  for g in sorted(adj[i]):
   if g in seen:continue
   seen.add(g)
   if g not in owners or visit(owners[g],seen):owners[g]=i;return True
  return False
 for i in range(n):visit(i,set())
 return sorted([[i,g] for g,i in owners.items()])

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('judgments',type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--allow-partial',action='store_true');a=p.parse_args()
 gold={r['id']:r for r in map(json.loads,(ROOT/'data/gold.jsonl').read_text().splitlines())}
 rows=[json.loads(s) for s in a.judgments.read_text().splitlines() if s.strip()]
 assert rows and len({r['id'] for r in rows})==len(rows),'Empty or duplicate IDs'
 assert set(r['id'] for r in rows)<=gold.keys(),'Unknown IDs'
 if not a.allow_partial:assert set(r['id'] for r in rows)==gold.keys(),'Require all 100 items; use --allow-partial for explicit subset'
 out=[]
 for r in rows:
  refs={c['claim_id'] for c in gold[r['id']]['claims']};n=len(r['predictions']);k=len(refs)
  for i,g in r['matches']:assert type(i) is int and 0<=i<n and g in refs,'Invalid match'
  chosen=maximum_matching(r['matches'],n);m=len(chosen)
  prec=m/n if n else 0;rec=m/k
  out.append({'id':r['id'],'predictions':n,'references':k,'matched':m,'reference_coverage':rec,'reference_alignment':prec,'reference_f1':2*prec*rec/(prec+rec) if prec+rec else 0,'count_compliance':int(3<=n<=5),'selected_matching':chosen})
 metrics=['reference_coverage','reference_alignment','reference_f1','count_compliance']
 result={'items':len(out),'macro_average':{k:sum(x[k] for x in out)/len(out) for k in metrics},'per_item':out,'note':'Scores are 0..1. Conditional on external match judgments; not factual accuracy or exhaustive quality.'}
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result['macro_average'],ensure_ascii=False))
if __name__=='__main__':main()
