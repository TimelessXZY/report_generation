"""Question-macro paired comparison; no uncalibrated duplicate thresholds."""
import argparse,collections,hashlib,json,os,sys,unicodedata
from pathlib import Path
import numpy as np
from common import ROOT,CFG,readl,save,digest
DIMS=['relevance','specificity','reasoning','grounding','boundaries','clarity']
p=argparse.ArgumentParser();p.add_argument('--split',choices=['dev','test','all'],default='dev');p.add_argument('--methods',nargs='+',default=CFG['methods']);p.add_argument('--require-complete',action='store_true');p.add_argument('--output-label',default=None);a=p.parse_args()
ids=CFG['dataset_ids'] if a.split=='all' else CFG[a.split+'_ids'];tasks={t['id']:t for t in readl(ROOT/'data/inputs.jsonl')}
out=ROOT/'analysis'/(a.output_label or a.split);out.mkdir(parents=True,exist_ok=True)
embpath=ROOT/'analysis/embedding_cache.json';cache=json.loads(embpath.read_text()) if embpath.exists() else {}
outputs={};texts={}
for m in a.methods:
 for q in ids:
  f=ROOT/'generation'/m/(q+'.json')
  if not f.exists():continue
  g=json.loads(f.read_text());outputs[m,q]=g
  for o in g['opinions']:
   t=(o['claim']+'\n'+o['reasoning']).strip()
   if t:texts[digest(t)]=t
missing={k:t for k,t in texts.items() if k not in cache}
if missing:
 from sentence_transformers import SentenceTransformer
 import torch
 modelpath=Path('/home/admin2024/repos/xzy_ReportGenerate/.runtime/bge-large-zh-v1.5')
 model=SentenceTransformer(str(modelpath),device='cuda' if torch.cuda.is_available() else 'cpu')
 model.max_seq_length=512
 vectors=model.encode(list(missing.values()),batch_size=32,normalize_embeddings=True,show_progress_bar=True)
 cache.update({k:v.tolist() for k,v in zip(missing,vectors)});save(embpath,cache)
 mf=ROOT/'analysis/embedding_model.json'
 if not mf.exists():
  hashes={}
  for f in modelpath.rglob('*'):
   if f.is_file():
    h=hashlib.sha256()
    with f.open('rb') as stream:
     for chunk in iter(lambda:stream.read(1024*1024*8),b''):h.update(chunk)
    hashes[str(f.relative_to(modelpath))]=h.hexdigest()
  save(mf,{'path':str(modelpath),'files_sha256':hashes,'normalized':True,'max_seq_length':512,'text':'claim + newline + reasoning; no query prefix','ASD':'mean((1-cosine)/2)'})
def asd(opinions):
 if any(not o['claim'].strip() or not o['reasoning'].strip() for o in opinions):return None
 if len(opinions)<2:return 0.
 v=np.array([cache[digest((o['claim']+'\n'+o['reasoning']).strip())] for o in opinions]);sim=np.clip(v@v.T,-1,1)
 return float(np.mean((1-sim[np.triu_indices(len(v),1)])/2))
def distinct(opinions):
 pairs=[]
 for o in opinions:
  s=''.join(c for c in unicodedata.normalize('NFKC',o['claim']+o['reasoning']).lower() if c.isalnum());pairs.extend(zip(s,s[1:]))
 return len(set(pairs))/len(pairs) if pairs else 0.
rows=[];disputes=[];agreement=[];pending=[]
for m in a.methods:
 for q in ids:
  if (m,q) not in outputs:pending.append([m,q,'missing_generation']);continue
  g=outputs[m,q];ops=g['opinions'];n=len(ops);row={'method':m,'id':q,'status':g['status'],'N':n,'count_compliance':int(3<=n<=4),'ASD':asd(ops) if g['status']=='ok' else None,'Distinct2':distinct(ops),'mean_length':float(np.mean([len(''.join((o['claim']+o['reasoning']).split())) for o in ops])) if n else 0}
  row.update({k:g.get('cost',{}).get(k,0) for k in ['calls','prompt_tokens','completion_tokens','transport_retries','request_seconds']});row['elapsed_seconds']=g.get('elapsed_seconds')
  refs=[r for o in ops for r in o['evidence_ids']];valid={e['id'] for e in tasks[q]['evidence']};row['citation_id_validity']=sum(isinstance(r,str) and r in valid for r in refs)/len(refs) if refs else 0
  row['citation_coverage']=sum(any(isinstance(r,str) and r in valid for r in o['evidence_ids']) for o in ops)/n if n else 0
  row['length_compliance']=sum(10<=len(''.join(o['claim'].split()))<=20 and 50<=len(''.join(o['reasoning'].split()))<=150 for o in ops)/n if n else 0
  if not n:
   # Network failures are missing observations, not evidence of algorithm weakness.
   network=g['status']=='failed' and 'Call failed' in g.get('error','')
   if network:pending.append([m,q,'transport_failure']);rows.append(row);continue
   row.update(Q=0.,VYR=0.,ASD_valid=0.,N_valid=0,Q_judge0=0.,Q_judge1=0.);row.update({d:0. for d in DIMS});rows.append(row);continue
  judged=[]
  for j in range(2):
   f=ROOT/'evaluation'/f'judge{j}'/m/(q+'.json')
   if not f.exists() or json.loads(f.read_text()).get('status')!='ok':break
   e=json.loads(f.read_text());byindex={o['prediction_index']:o for o in e['opinions']};ordered=[None]*n
   for k,original in enumerate(e['permutation']):ordered[original]=byindex[k]
   judged.append(ordered)
  if len(judged)!=2:pending.append([m,q,'missing_judgment']);rows.append(row);continue
  scores=np.array([[[o['scores'][d] for d in DIMS] for o in js] for js in judged],dtype=float)
  # Blank required fields cannot receive positive quality scores.
  for k,o in enumerate(ops):
   if not o['claim'].strip() or not o['reasoning'].strip():scores[:,k,:]=0
  avg=scores.mean(axis=0);passing=np.all(avg[:,:4]>=3,axis=1)
  row.update(Q=float(avg.mean()),VYR=float(passing.mean()),ASD_valid=asd([o for k,o in enumerate(ops) if passing[k]]),N_valid=int(passing.sum()),Q_judge0=float(scores[0].mean()),Q_judge1=float(scores[1].mean()))
  row.update({d:float(avg[:,k].mean()) for k,d in enumerate(DIMS)})
  for k in range(n):
   reasons=[]
   if np.any(np.abs(scores[0,k]-scores[1,k])>=2):reasons.append('dimension_difference_at_least_2')
   if min(scores[:,k,3])<=1:reasons.append('grounding_at_most_1')
   if bool(np.all(scores[0,k,:4]>=3))!=bool(np.all(scores[1,k,:4]>=3)):reasons.append('qualification_disagreement')
   if any(x.get('central') and x.get('status') in ['unverified','contradicted'] for js in judged for x in (js[k].get('fact_checks') or []) if isinstance(x,dict)):reasons.append('central_fact_unverified_or_contradicted')
   if any(js[k].get('needs_review') for js in judged):reasons.append('judge_requests_review')
   if reasons:disputes.append({'method':m,'id':q,'opinion_index':k,'reasons':reasons,'scores':scores[:,k,:].tolist(),'claim':ops[k]['claim']})
   for di,d in enumerate(DIMS):agreement.append({'method':m,'id':q,'dimension':d,'a':int(scores[0,k,di]),'b':int(scores[1,k,di])})
  rows.append(row)
metrics=['Q','ASD','VYR','ASD_valid','Distinct2','N','N_valid','mean_length','count_compliance','length_compliance','citation_id_validity','citation_coverage','Q_judge0','Q_judge1']+DIMS+['calls','prompt_tokens','completion_tokens','request_seconds','elapsed_seconds']
summary={}
for m in a.methods:
 rr=[r for r in rows if r['method']==m]
 summary[m]={'expected':len(ids),'generated':len(rr),'generation_ok':sum(r['status']=='ok' for r in rr),'quality_complete':sum('Q' in r for r in rr)}
 for k in metrics:
  vals=[r[k] for r in rr if r.get(k) is not None];summary[m][k]=float(np.mean(vals)) if vals else None
paired=[];index={(r['method'],r['id']):r for r in rows};rng=np.random.default_rng(CFG['seed'])
for ours in ['Ours_native','Ours_v2','Ours_v3']:
 if ours not in a.methods:continue
 for baseline in ['B0','B1','B2']:
  if baseline not in a.methods:continue
  for subset in ['all_available','both_N3','both_N4']:
   for metric in ['Q','ASD','VYR']:
    delta=[];qids=[]
    for q in ids:
     x=index.get((ours,q),{});y=index.get((baseline,q),{})
     if x.get(metric) is None or y.get(metric) is None:continue
     if subset.startswith('both_N') and (x.get('N')!=int(subset[-1]) or y.get('N')!=int(subset[-1])):continue
     delta.append(x[metric]-y[metric]);qids.append(q)
    if not delta:continue
    ar=np.array(delta);boots=rng.choice(ar,size=(CFG['bootstrap_replicates'],len(ar)),replace=True).mean(axis=1)
    paired.append({'ours':ours,'baseline':baseline,'subset':subset,'metric':metric,'n':len(ar),'mean_difference':float(ar.mean()),'ci95':np.quantile(boots,[.025,.975]).tolist(),'win_rate':float(np.mean(ar>1e-9)),'tie_rate':float(np.mean(np.abs(ar)<=1e-9)),'ids':qids})
from sklearn.metrics import cohen_kappa_score
agree={}
for d in DIMS:
 rr=[r for r in agreement if r['dimension']==d]
 if rr:
  x=np.array([r['a'] for r in rr]);y=np.array([r['b'] for r in rr]);agree[d]={'n':len(rr),'MAE':float(np.abs(x-y).mean()),'within_one':float((np.abs(x-y)<=1).mean()),'quadratic_weighted_kappa':(lambda k:float(k) if np.isfinite(k) else None)(cohen_kappa_score(x,y,labels=list(range(6)),weights='quadratic'))}
for filename,obj in [('rows.json',rows),('summary.json',summary),('paired_comparisons.json',paired),('review_queue.json',disputes),('judge_agreement.json',agree),('pending.json',pending)]:save(out/filename,obj)
import csv
with (out/'rows.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=['method','id','status']+metrics);w.writeheader();w.writerows({k:r.get(k) for k in w.fieldnames} for r in rows)
print(json.dumps({'split':a.split,'pending':len(pending),'summary':summary},ensure_ascii=False,indent=2))
if a.require_complete and pending:raise RuntimeError('Incomplete experiment; cannot publish final comparison')
