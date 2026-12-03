from pathlib import Path
import json,shutil,hashlib,subprocess
BASE=Path(__file__).resolve().parents[1]
OLD=BASE.parent/'experiments/pengpai30_20261201_v1'
cfg=json.loads((OLD/'config/experiment.json').read_text())
cfg.update(methods=['P1','P2','P3','P4'],repeats=1,temperature=.3,agents=5,rounds=2,distant_peers=2,embedding='/home/admin2024/repos/xzy_ReportGenerate/.runtime/bge-large-zh-v1.5',comparison='supplementary descriptive; original test has already been inspected',variant='natural',matched_budget_status='not yet run; no equal-budget claim',human_calibration='not performed')
for i in range(1):
 r=BASE/'runs'/f'natural_r{i+1}'
 for d in ['config','data','logs','generation','evaluation','analysis']:(r/d).mkdir(parents=True,exist_ok=True)
 c={**cfg,'run_id':f'natural_r{i+1}','seed':20261202+i}
 (r/'config/experiment.json').write_text(json.dumps(c,ensure_ascii=False,indent=2)+'\n')
 for name in ['inputs.jsonl','native_inputs.jsonl']:shutil.copy2(OLD/'data'/name,r/'data'/name)
 shutil.copy2(OLD/'config/rubric_v2.md',r/'config/rubric_v2.md')
for name in ['evaluate.py','analyze.py','token_transport.py']:shutil.copy2(OLD/'code'/name,BASE/'code'/name)
sources={}
for repo in ['Creative-MAD','SuperWriter']:
 p=BASE/'upstream'/repo;sources[repo]={'url':subprocess.check_output(['git','-C',str(p),'remote','get-url','origin'],text=True).strip(),'commit':subprocess.check_output(['git','-C',str(p),'rev-parse','HEAD'],text=True).strip()}
(BASE/'config/upstream.json').write_text(json.dumps(sources,indent=2)+'\n')
print('Prepared 1 run; no requests made')
