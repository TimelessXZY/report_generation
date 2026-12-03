"""Development-only decision, frozen before the candidate is generated."""
import json,subprocess,sys,time
from common import ROOT,CFG,save,digest
py=sys.executable;cfg=json.loads((ROOT/'config/improved_v3.json').read_text())
while True:
 ready=True
 for q in CFG['dev_ids']:
  for j in range(2):
   p=ROOT/'evaluation'/f'judge{j}'/'Ours_v3'/(q+'.json')
   if not p.exists():ready=False
   elif json.loads(p.read_text())['status']!='ok':raise RuntimeError('Development failed: '+str(p))
 if ready:break
 time.sleep(10)
with (ROOT/'logs/analysis_dev_v3.log').open('w') as log:subprocess.run([py,str(ROOT/'code/analyze.py'),'--split','dev','--methods','Ours_v3','--output-label','dev_v3','--require-complete'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
s=json.loads((ROOT/'analysis/dev_v3/summary.json').read_text())['Ours_v3'];rule=cfg['promotion_rule'];promote=s['quality_complete']==6 and s['Q']>=rule['Q_at_least'] and s['ASD']>=rule['ASD_at_least']
d={'time':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'promote':promote,'rule':rule,'dev_result':s,'frozen_candidate_config_digest':digest(cfg),'test_scores_inspected_for_this_decision':False};save(ROOT/'config/v3_decision.json',d);print('V3_DEVELOPMENT_DECISION',promote,'Q',s['Q'],'ASD',s['ASD'],flush=True)
with (ROOT/'WORK_LOG.md').open('a') as f:f.write('\n- '+d['time']+'：v3仅按预注册开发集门槛决策，promote='+str(promote)+'；Q='+str(s['Q'])+'，ASD='+str(s['ASD'])+'。\n')
if not promote:sys.exit(0)
with (ROOT/'logs/generation_v3_test.log').open('w') as glog,(ROOT/'logs/evaluation_v3_all.log').open('w') as elog:
 evaluator=subprocess.Popen([py,'-u',str(ROOT/'code/resume_transport.py'),'evaluate','--watch','--methods','Ours_v3'],cwd=ROOT,stdout=elog,stderr=subprocess.STDOUT)
 subprocess.run([py,'-u',str(ROOT/'code/resume_transport.py'),'generate_v3','--split','test'],cwd=ROOT,stdout=glog,stderr=subprocess.STDOUT,check=True)
 if evaluator.wait()!=0:raise RuntimeError('v3 evaluation failed')
save(ROOT/'config/v3_complete.json',{'time':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'status':'complete'});print('V3_COMPLETE',flush=True)
