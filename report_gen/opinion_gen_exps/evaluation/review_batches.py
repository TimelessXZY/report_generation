"""Lossless deduplicated viewing of frozen anonymous packets, never expose method mapping."""
import argparse,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];base=ROOT/'results/pilot_v4_patch1/evaluation'
def read(p):return [json.loads(l) for l in p.read_text().splitlines()]
def prepare():
 done={x['pair_id'] for x in read(base/'judgments.jsonl')};out=base/'review_batches';out.mkdir(exist_ok=True)
 for order in (0,1):
  groups={}
  for dim in ('IF','Quality'):
   for r in read(base/f'{dim}_order{order}.jsonl'):
    if r['pair_id'] in done:continue
    key=hashlib.sha256(r['instruction'].encode()).hexdigest();groups.setdefault(key,[]).append(r)
  for n,(key,rs) in enumerate(sorted(groups.items())):
   texts=sorted({r[k] for r in rs for k in ('Answer A','Answer B')},key=lambda s:hashlib.sha256(s.encode()).hexdigest())
   labels={t:chr(97+i) for i,t in enumerate(texts)}
   rs=sorted(rs,key=lambda r:(r['dimension'],r['pair_id']))
   packet={'instruction':rs[0]['instruction'],'texts':{labels[t]:t for t in texts},'comparisons':[{'index':i,'pair_id':r['pair_id'],'dimension':r['dimension'],'A':labels[r['Answer A']],'B':labels[r['Answer B']]} for i,r in enumerate(rs)]}
   (out/f'order{order}_{n:03}.json').write_text(json.dumps(packet,ensure_ascii=False,indent=2))
 print('Prepared lossless grouped views; no method labels or prior scores')
def show(order,index):
 p=base/'review_batches'/f'order{order}_{index:03}.json';x=json.loads(p.read_text());print('BATCH',order,index);print('INSTRUCTION:',x['instruction'])
 for label,t in x['texts'].items():print('\nTEXT',label,':',t)
 print('\nCOMPARISONS (winner must be original A/B/tie, not text letter):')
 for r in x['comparisons']:print(r['index'],r['dimension'],'A='+r['A'],'B='+r['B'])
def submit(order,index,decisions):
 x=json.loads((base/'review_batches'/f'order{order}_{index:03}.json').read_text());old=read(base/'judgments.jsonl');seen={j['pair_id'] for j in old};new=[]
 if len(decisions)!=len(x['comparisons']):raise ValueError('Missing comparison')
 for r,(winner,reason) in zip(x['comparisons'],decisions):
  if winner not in ('A','B','tie') or not reason.strip() or r['pair_id'] in seen:raise ValueError('Invalid/duplicate judgment')
  new.append({'pair_id':r['pair_id'],'dimension':r['dimension'],'winner':winner,'reason':reason});seen.add(r['pair_id'])
 with (base/'judgments.jsonl').open('a') as f:
  for j in new:f.write(json.dumps(j,ensure_ascii=False)+'\n')
 print('Saved',len(new),'total',len(seen),'/800')
if __name__=='__main__':
 import sys
 if sys.argv[1]=='prepare':prepare()
 else:show(int(sys.argv[1]),int(sys.argv[2]))
