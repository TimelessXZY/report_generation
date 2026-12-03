"""Descriptive follow-up comparisons after final results; no algorithm tuning."""
import hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];cfg=json.loads((ROOT/'config/experiment.json').read_text());rows=json.loads((ROOT/'analysis/test/rows.json').read_text());index={(r['method'],r['id']):r for r in rows};rng=np.random.default_rng(cfg['seed']+17);comparisons=[]
for a,b in [('Ours_v2','Ours_native'),('B1','B0')]:
 for metric in ['Q','ASD','VYR']:
  delta=np.array([index[a,q][metric]-index[b,q][metric] for q in cfg['test_ids']]);boot=rng.choice(delta,(2000,len(delta)),replace=True).mean(axis=1)
  comparisons.append({'a':a,'b':b,'metric':metric,'n':len(delta),'mean_difference':float(delta.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist()})
matched=[]
for q in cfg['dataset_ids']:
 a=next((ROOT/'generation/B0/traces'/q).glob('*.json'));b=ROOT/'generation/B1/traces'/q/a.name
 x=json.loads(a.read_text());y=json.loads(b.read_text())
 assert x['request']==y['request']
 matched.append({'id':q,'same_request':True,'same_response_text':x['response']['choices'][0]['message']['content']==y['response']['choices'][0]['message']['content']})
out={'status':'post_hoc_descriptive','seed':cfg['seed']+17,'bootstrap_replicates':2000,'comparisons':comparisons,'identical_B0_B1_initial_requests':len(matched),'identical_response_texts':sum(x['same_response_text'] for x in matched),'seed_observation':matched}
(ROOT/'analysis/test/additional_comparisons.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='seed_observation'},ensure_ascii=False,indent=2))
