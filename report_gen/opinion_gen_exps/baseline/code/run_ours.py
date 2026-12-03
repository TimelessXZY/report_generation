"""Repeat frozen project variants unchanged, using the same per-run transport."""
import argparse,sys,json,time,concurrent.futures,traceback
from dataclasses import asdict
from common import ROOT,BASE,CFG,Client,readl,save
p=argparse.ArgumentParser();p.add_argument('--method',choices=['Ours_native','Ours_v2'],required=True);p.add_argument('--split',choices=['all','dev','test'],default='all');a=p.parse_args()
source=BASE.parent/'experiments/pengpai30_20261201_v1/source'/('project' if a.method=='Ours_native' else 'improved')
sys.path.insert(0,str(source))
from modules.agentic_report.workflow import run_agentic_report_game
ids=CFG['dataset_ids'] if a.split=='all' else CFG[a.split+'_ids']
tasks=[r for r in readl(ROOT/'data/native_inputs.jsonl') if r['id'] in ids]
def work(t):
 dest=ROOT/'generation'/a.method/(t['id']+'.json')
 if dest.exists():return
 c=Client(ROOT/'generation'/a.method/'traces'/t['id']);start=time.monotonic();d={'id':t['id'],'method':a.method,'run_id':CFG['run_id'],'split':'dev' if t['id'] in CFG['dev_ids'] else 'test','status':'failed','opinions':[]}
 try:
  r=run_agentic_report_game(**t['native_input'],llm=c,debate_rounds=CFG['debate_rounds'])
  d.update(status='ok',native_result=asdict(r),opinions=[{'claim':x.title,'reasoning':x.explanation,'evidence_ids':[e.paragraph_id for e in x.evidence_refs]} for x in r.claims])
 except Exception as e:d['error']=type(e).__name__+': '+str(e)[:200];traceback.print_exc()
 d.update(cost=c.cost(),elapsed_seconds=time.monotonic()-start);save(dest,d);print('FINISHED',a.method,t['id'],d['status'],flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(work,tasks))
