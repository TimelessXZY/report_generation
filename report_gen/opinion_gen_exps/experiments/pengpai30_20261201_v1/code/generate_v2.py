import argparse,concurrent.futures,json,sys,time,traceback
from dataclasses import asdict
from common import ROOT,CFG,Client,readl,save,digest
sys.path.insert(0,str(ROOT/'source/improved'))
from modules.agentic_report.workflow import run_agentic_report_game

def main():
 p=argparse.ArgumentParser();p.add_argument('--split',choices=['dev','test','all'],default='dev');a=p.parse_args()
 native=readl(ROOT/'data/native_inputs.jsonl');ids=CFG['dataset_ids'] if a.split=='all' else CFG[a.split+'_ids'];native=[r for r in native if r['id'] in ids]
 snapshot={'config':digest(CFG),'improved':digest(json.loads((ROOT/'config/improved_v2.json').read_text())),'code':digest(Path(__file__).read_text())}
 fp=ROOT/'generation/Ours_v2/frozen.json'
 if fp.exists() and json.loads(fp.read_text())!=snapshot:raise RuntimeError('Frozen v2 mismatch')
 save(fp,snapshot)
 def work(t):
  qid=t['id'];dest=ROOT/'generation/Ours_v2'/(qid+'.json')
  if dest.exists():return
  c=Client(ROOT/'generation/Ours_v2/traces'/qid);start=time.monotonic();d={'id':qid,'method':'Ours_v2','split':'dev' if qid in CFG['dev_ids'] else 'test','status':'failed','opinions':[]}
  try:
   r=run_agentic_report_game(**t['native_input'],llm=c,debate_rounds=CFG['debate_rounds']);d.update(status='ok',native_result=asdict(r),opinions=[{'claim':x.title,'reasoning':x.explanation,'evidence_ids':[e.paragraph_id for e in x.evidence_refs],'role':x.role,'stance':x.stance,'confidence':x.confidence} for x in r.claims])
  except Exception as e:d['error']=type(e).__name__+': '+str(e)[:200];traceback.print_exc()
  d.update(cost=c.cost(),elapsed_seconds=time.monotonic()-start);save(dest,d);print('FINISHED Ours_v2',qid,d['status'],len(d['opinions']),flush=True)
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(work,native))
 print('V2_GENERATION_COMPLETE',flush=True)
if __name__=='__main__':
 from pathlib import Path
 main()
