"""Transport-only recovery. Does not change prompts, model, sampling or algorithm.
Archives failed packets and stale empty judgments; reuses successful call caches.
"""
import argparse,fcntl,json,os,runpy,sys,threading,time,shutil
from pathlib import Path
import requests
from common import ROOT,save
p=argparse.ArgumentParser();p.add_argument('target',choices=['generate','generate_v2','evaluate']);p.add_argument('args',nargs=argparse.REMAINDER);a=p.parse_args()
stamp=time.strftime('%Y%m%dT%H%M%S');archive=ROOT/'logs/transport_recovery'/stamp
# One recovery runner per target only. All model calls share a cross-process lock.
if a.target.startswith('generate'):
 methods=['Ours_v2'] if a.target=='generate_v2' else ['Ours_native','B0','B1','B2']
 for m in methods:
  for f in (ROOT/'generation'/m).glob('PP*.json'):
   if json.loads(f.read_text())['status']=='failed':
    dest=archive/f.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.move(f,dest)
    for j in range(2):
     ev=ROOT/'evaluation'/f'judge{j}'/m/f.name
     if ev.exists():
      dst=archive/ev.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.move(ev,dst)
  for f in (ROOT/'generation'/m/'traces').glob('*/*.json'):
   if json.loads(f.read_text()).get('status')=='failed':
    dest=archive/f.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.move(f,dest)
elif a.target=='evaluate':
 for f in (ROOT/'evaluation').glob('judge*/*/PP*.json'):
  if json.loads(f.read_text()).get('status')=='failed':
   dest=archive/f.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.move(f,dest)
original=requests.post
local=threading.BoundedSemaphore(4)
def post(*args,**kwargs):
 model=kwargs.get('json',{}).get('model','unknown');name=model.replace('/','_')
 gate=ROOT/'logs'/('transport_gate_'+name+'.lock')
 with local:
  for k in range(9):
   with open(gate,'a+') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX);lock.seek(0)
    try:last=float(lock.read())
    except ValueError:last=0
    time.sleep(max(0,last+2-time.time()));lock.seek(0);lock.truncate();lock.write(str(time.time()));lock.flush()
   r=original(*args,**kwargs)
   if r.status_code!=429:return r
   record={'time':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'model':model,'status':429,'retry':k+1,'body':r.text[:700],'delay':min(30*(k+1),120)}
   with open(ROOT/'logs/transport_recovery.jsonl','a') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
   with open(gate,'a+') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX);lock.seek(0);lock.truncate();lock.write(str(time.time()+record['delay']));lock.flush()
   print('RATE_LIMIT',model,'retry',k+1,'delay',record['delay'],flush=True)
  return r
requests.post=post
save(archive/'recovery.json',{'target':a.target,'args':a.args,'transport':'up to4 inflight, model request starts >=2 seconds apart, shared429 cooldown30..120 seconds; unchanged scientific configuration','successful_caches':'reused'})
sys.argv=[str(ROOT/'code'/(a.target+'.py'))]+a.args
runpy.run_path(sys.argv[0],run_name='__main__')
