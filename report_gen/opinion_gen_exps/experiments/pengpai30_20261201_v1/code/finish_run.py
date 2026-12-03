"""Complete the frozen candidate and render only after all outputs/judgments exist."""
import json,subprocess,sys,time
from common import ROOT,CFG,save,digest
py=sys.executable
if not (ROOT/'config/test_decision.json').exists():save(ROOT/'config/test_decision.json',{'time':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'decision':'Evaluate the already-frozen v2 on all24 held-out questions after development generation is functional, regardless of development ranking. No further prompt/algorithm tuning.','basis':'Static code defects and development execution traces; test outputs and scores not inspected for optimization.','v2_manifest_digest':digest(json.loads((ROOT/'config/improved_v2.json').read_text()))})
def generated(method,ids):
 for q in ids:
  f=ROOT/'generation'/method/(q+'.json')
  if not f.exists():return False
  if json.loads(f.read_text())['status']!='ok':raise RuntimeError('Generation failed: '+str(f))
 return True
while not generated('Ours_v2',CFG['dev_ids']):time.sleep(15)
print('DEVELOPMENT_GENERATION_FUNCTIONAL; run frozen test candidate',flush=True)
with (ROOT/'logs/generation_v2_test.log').open('a') as log:
 subprocess.run([py,'-u',str(ROOT/'code/resume_transport.py'),'generate_v2','--split','test'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
methods=CFG['methods']+['Ours_v2']
while True:
 complete=all(generated(m,CFG['dataset_ids']) for m in methods)
 if complete:
  for m in methods:
   for q in CFG['dataset_ids']:
    for j in range(2):
     f=ROOT/'evaluation'/f'judge{j}'/m/(q+'.json')
     if not f.exists():complete=False;continue
     if json.loads(f.read_text())['status'] not in ['ok','empty_generation']:raise RuntimeError('Judge failed: '+str(f))
 if complete:break
 time.sleep(15)
for split in ['dev','test','all']:
 with (ROOT/'logs'/('analysis_'+split+'_final.log')).open('w') as log:subprocess.run([py,str(ROOT/'code/analyze.py'),'--split',split,'--methods']+methods+['--require-complete'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
subprocess.run([py,str(ROOT/'code/audit.py')],cwd=ROOT,check=True)
subprocess.run([py,str(ROOT/'code/examples.py')],cwd=ROOT,check=True)
subprocess.run([py,str(ROOT/'code/report.py')],cwd=ROOT,check=True)
with (ROOT/'WORK_LOG.md').open('a') as f:f.write('\n- '+time.strftime('%Y-%m-%d %H:%M:%S%z')+'：150份生成、300份双模型评审处理完毕，按开发/测试/全量汇总，生成报告。\n')
print('ALL_COMPLETE',flush=True)
