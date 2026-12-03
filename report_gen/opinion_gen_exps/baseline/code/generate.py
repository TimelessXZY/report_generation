import argparse,concurrent.futures,json,time,traceback,hashlib
from common import BASE,ROOT,CFG,Client,save,readl
from adapters import creative,superwriter,opinions

def main():
 p=argparse.ArgumentParser();p.add_argument('--split',choices=['dev','test','all'],default='dev');p.add_argument('--methods',nargs='+',default=CFG['methods']);p.add_argument('--ids',nargs='+');p.add_argument('--workers',type=int,default=4);a=p.parse_args()
 tasks=readl(ROOT/'data/inputs.jsonl');ids=a.ids or (CFG['dataset_ids'] if a.split=='all' else CFG[a.split+'_ids']);tasks=[t for t in tasks if t['id'] in ids]
 files=[BASE/'code'/x for x in ['generate.py','common.py','adapters.py']]+[ROOT/'config/experiment.json',ROOT/'data/inputs.jsonl']
 frozen={str(f.relative_to(BASE)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
 fp=ROOT/'config/generation_frozen.json'
 if fp.exists() and json.loads(fp.read_text())!=frozen:raise RuntimeError('Frozen source/config changed; use new run')
 save(fp,frozen)
 def worker(pair):
  t,m=pair;dest=ROOT/'generation'/m/(t['id']+'.json')
  if dest.exists():return
  c=Client(ROOT/'generation'/m/'traces'/t['id']);start=time.monotonic();d={'id':t['id'],'method':m,'run_id':CFG['run_id'],'split':'dev' if t['id'] in CFG['dev_ids'] else 'test','status':'failed','opinions':[]}
  try:
   raw,details=superwriter(t,c) if m=='P4' else creative(t,m,c)
   d.update(raw_final=raw,algorithm_trace=details)
   try:ops=opinions(raw)
   except (ValueError,KeyError,TypeError) as err:
    # Uniform one-shot syntax repair only, recorded and charged; never score-based.
    repaired=c.chat('只修复以下观点答案的JSON语法和字段名称，不新增、删除、改写观点内容。结构为{"opinions":[{"claim":"标题","reasoning":"解释","evidence_ids":["材料ID"]}]}。\n原文：'+raw,.0,'你是JSON格式修复器。保持原内容不变。')
    d['format_repair']={'error':str(err),'raw':repaired};ops=opinions(repaired)
   d.update(status='ok',opinions=ops)
  except Exception as e:d['error']=type(e).__name__+': '+str(e)[:250];traceback.print_exc()
  d.update(cost=c.cost(),elapsed_seconds=time.monotonic()-start);save(dest,d);print('FINISHED',m,t['id'],d['status'],len(d['opinions']),flush=True)
 with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:list(pool.map(worker,[(t,m) for t in tasks for m in a.methods]))
 print('GENERATION_COMPLETE',flush=True)
if __name__=='__main__':main()
