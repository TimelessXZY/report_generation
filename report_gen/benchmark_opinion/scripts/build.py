"""Deterministic sampling and assembly; semantic annotations authored by the assistant."""
import json,random,re,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SOURCE=Path('/home/admin2024/repos/report_gen/pengpai_shelun/pengpai_shelun_raw.jsonl')
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def readl(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def prepare():
 rows=readl(SOURCE);pool=[];seen_ids=set();seen_text=set();excluded=[]
 for lineno,r in enumerate(rows,1):
  t=r.get('content','');key=re.sub(r'\s+','',t)
  reason='empty_or_short' if len(key)<300 else 'duplicate_id' if str(r.get('contId')) in seen_ids else 'duplicate_content' if sha(key) in seen_text else None
  if reason:excluded.append({'line':lineno,'reason':reason});continue
  seen_ids.add(str(r.get('contId')));seen_text.add(sha(key));r=dict(r);r['source_line']=lineno;r['content_sha256']=sha(t)
  r['sentences']=[{'sid':i,'text':m.group(),'start':m.start(),'end':m.end()} for i,m in enumerate(re.finditer(r'[^。！？\n]+[。！？\n]*',t))]
  assert ''.join(s['text'] for s in r['sentences'])==t
  pool.append(r)
 selected=random.Random(20261127).sample(pool,100)
 for i,r in enumerate(selected,1):r['benchmark_id']=f'PP-OP-{i:03}'
 dest=ROOT/'data/sampled_articles.json'
 if dest.exists():assert json.loads(dest.read_text())==selected,'Frozen sample changed'
 else:write(dest,selected)
 write(ROOT/'reports/sampling_manifest.json',{'seed':20261127,'source':str(SOURCE),'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'raw_count':len(rows),'eligible_count':len(pool),'sample_count':100,'excluded':excluded,'selection':'uniform random without replacement after exact ID/content dedup and minimum 300 non-whitespace characters; no topic/quality cherry-picking','selected':[{'id':r['benchmark_id'],'contId':r['contId'],'source_line':r['source_line'],'sha256':r['content_sha256']} for r in selected]})
 print('raw',len(rows),'eligible',len(pool),'excluded',len(excluded),'selected',len(selected))
def show(start,count=5):
 rows=json.loads((ROOT/'data/sampled_articles.json').read_text())
 for r in rows[start-1:start-1+count]:
  print('\nARTICLE',r['benchmark_id'],r['title'],r['pubTime'])
  for s in r['sentences']:print(f"[{s['sid']}] {s['text']}")
def add(n,question,background,background_sids,claims):
 r=json.loads((ROOT/'data/sampled_articles.json').read_text())[n-1]
 assert 3<=len(claims)<=5
 out={'id':r['benchmark_id'],'question':question,'background':background,'background_source_sids':background_sids,'claims':[],'annotation_provenance':'current assistant full-text close reading; not independently human-verified'}
 for i,(perspective,claim,sids) in enumerate(claims,1):
  if isinstance(sids,int):sids=[sids]
  spans=[r['sentences'][j] for j in sids]
  assert all(r['content'][s['start']:s['end']]==s['text'] for s in spans)
  out['claims'].append({'claim_id':f'{r["benchmark_id"]}-C{i}','perspective':perspective,'claim':claim,'evidence_spans':spans,'stance':'article_author_position'})
 p=ROOT/'annotations'/f'{r["benchmark_id"]}.json'
 if p.exists():raise ValueError('Annotation already exists')
 write(p,out)
if __name__=='__main__':
 if sys.argv[1]=='prepare':prepare()
 else:show(int(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 5)
