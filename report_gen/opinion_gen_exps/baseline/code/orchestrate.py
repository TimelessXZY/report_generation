"""Resumable sequential repetitions; judge processes overlap generation per run."""
from pathlib import Path
import subprocess,sys,os,json,time,hashlib
BASE=Path(__file__).resolve().parents[1];PY=sys.executable
METHODS=['P1','P2','P3','P4','Ours_native','Ours_v2']
def status():
 rows=[]
 for r in [BASE/'runs/natural_r1']:
  for m in METHODS:
   gs=[json.loads(f.read_text()) for f in (r/'generation'/m).glob('*.json')]
   js=[json.loads(f.read_text()) for j in range(2) for f in (r/'evaluation'/f'judge{j}'/m).glob('*.json')]
   rows.append({'run':r.name,'method':m,'generated':len(gs),'ok':sum(x['status']=='ok' for x in gs),'judgments':len(js),'judgments_ok':sum(x['status']=='ok' for x in js)})
 text='# 实验进展\n\n更新时间：'+time.strftime('%Y-%m-%d %H:%M:%S %z')+'。按用户要求仅跑1次，6方法×30题；总180份生成、360份双模型评审。第二、三轮已取消。\n\n|重复|方法|生成/30|成功生成|评审/60|成功评审|\n|---|---|---:|---:|---:|---:|\n'
 for x in rows:text+=f'|{x["run"]}|{x["method"]}|{x["generated"]}|{x["ok"]}|{x["judgments"]}|{x["judgments_ok"]}|\n'
 text+='\n该进度不代表得分。网络故障单列，尚未完成的实验不填最终成绩。等预算与新题验证未完成。\n'
 (BASE/'STATUS.md').write_text(text)
 return rows


class AdoptedProcess:
 def __init__(self,pid,cmd):self.pid=pid;self.cmd=cmd;self.returncode=None
 def poll(self):
  try:args=(Path('/proc')/str(self.pid)/'cmdline').read_bytes().split(b'\0')
  except OSError:args=[]
  if [x.decode() for x in args[1:] if x]==self.cmd:return None
  self.returncode=0;return 0
 def terminate(self):
  import signal
  if self.poll() is None:os.kill(self.pid,signal.SIGTERM)
 def wait(self):
  while self.poll() is None:time.sleep(1)
  return self.returncode

def attach_or_launch(cmd,**kwargs):
 for path in Path('/proc').iterdir():
  if not path.name.isdigit():continue
  try:args=(path/'cmdline').read_bytes().split(b'\0')
  except OSError:continue
  if [x.decode() for x in args[1:] if x]==cmd[1:]:
   print('ADOPT_EXISTING',path.name,cmd[1:],flush=True)
   return AdoptedProcess(int(path.name),cmd[1:])
 return subprocess.Popen(cmd,**kwargs)

def run(cmd,r,name,env):
 with (r/'logs'/name).open('a') as log:
  p=attach_or_launch([PY,*cmd],stdout=log,stderr=subprocess.STDOUT,env=env)
  while p.poll() is None:status();time.sleep(15)
  if p.returncode:raise RuntimeError(f'{name} failed exit={p.returncode}')

def main():
 # Operational logs do not contain credentials or request headers.
 for i in [1]:
  r=BASE/'runs'/f'natural_r{i}';env={**os.environ,'BASELINE_RUN_ROOT':str(r)}
  print('RUN_START',r.name,flush=True)
  with (r/'logs/evaluate.log').open('a') as elog:
   judge=attach_or_launch([PY,str(BASE/'code/evaluate.py'),'--watch','--methods',*METHODS],env=env,stdout=elog,stderr=subprocess.STDOUT)
   try:
    run([str(BASE/'code/generate.py'),'--split','dev'],r,'generation_dev.log',env)
    # The gate checks mechanical execution only, never quality rank.
    dev_ids=json.loads((r/'config/experiment.json').read_text())['dev_ids']
    dev=[json.loads((r/'generation'/m/(q+'.json')).read_text()) for m in METHODS[:4] for q in dev_ids]
    failures=[(x['method'],x['id'],x.get('error')) for x in dev if x['status']!='ok']
    (r/'config/dev_execution_gate.json').write_text(json.dumps({'rule':'all dev tasks execute and parse; no score gate','passed':not failures,'failures':failures},ensure_ascii=False,indent=2))
    if failures:raise RuntimeError('Development execution failures: inspect before held-out descriptive run')
    run([str(BASE/'code/generate.py'),'--split','test'],r,'generation_test.log',env)
    for m in METHODS[4:]:run([str(BASE/'code/run_ours.py'),'--method',m],r,'generation_'+m+'.log',env)
    while judge.poll() is None:status();time.sleep(15)
    if judge.returncode:raise RuntimeError('Evaluator failed')
   except BaseException:
    judge.terminate();judge.wait();raise
  for split in ['dev','test','all']:run([str(BASE/'code/analyze.py'),'--split',split,'--methods',*METHODS,'--require-complete'],r,'analysis_'+split+'.log',env)
  print('RUN_COMPLETE',r.name,flush=True)
 status();subprocess.run([PY,str(BASE/'code/summarize.py')],check=True);print('ALL_COMPLETE',flush=True)
if __name__=='__main__':
 state=BASE/'RUN_STATE.json'
 state.write_text(json.dumps({'status':'running','updated_at':time.strftime('%Y-%m-%dT%H:%M:%S%z')}))
 try:main()
 except BaseException as e:
  status()
  state.write_text(json.dumps({'status':'failed','error':str(e),'updated_at':time.strftime('%Y-%m-%dT%H:%M:%S%z')},ensure_ascii=False))
  with (BASE/'STATUS.md').open('a') as f:f.write('\n**任务已停止：** '+str(e)+'。请查看RUN_STATE.json及服务日志。\n')
  raise
 else:state.write_text(json.dumps({'status':'complete','updated_at':time.strftime('%Y-%m-%dT%H:%M:%S%z')}))

