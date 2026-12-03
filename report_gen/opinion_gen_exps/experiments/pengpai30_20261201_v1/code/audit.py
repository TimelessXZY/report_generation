"""Audit frozen data/code, saved call status and native judge default paths."""
import collections,hashlib,json,re
from pathlib import Path
from common import ROOT,CFG,save
manifest=json.loads((ROOT/'manifest.json').read_text());checks=[]
for group,base in [('data_sha256',ROOT/'data'),('project_code_sha256',ROOT/'source/project')]:
 for name,h in manifest[group].items():checks.append({'file':str((base/name).relative_to(ROOT)),'match':hashlib.sha256((base/name).read_bytes()).hexdigest()==h})
counts={};defaults=[];truncated=[]
for area in ['generation','evaluation']:
 for f in (ROOT/area).rglob('*.json'):
  if 'traces' not in f.parts:continue
  x=json.loads(f.read_text());key='/'.join(f.relative_to(ROOT).parts[:2]);c=counts.setdefault(key,collections.Counter());c[x.get('status','unknown')]+=1
  if x.get('status')!='ok':continue
  reply=x['response']['choices'][0];c['prompt_tokens']+=x['response'].get('usage',{}).get('prompt_tokens',0);c['completion_tokens']+=x['response'].get('usage',{}).get('completion_tokens',0)
  if reply.get('finish_reason')=='length':truncated.append(str(f.relative_to(ROOT)))
  sys=x['request']['messages'][0].get('content','')
  if area=='generation' and ('支持方视角裁判' in sys or '质疑方视角裁判' in sys):
   raw=reply['message']['content'];fence=re.search(r'```(?:json)?\s*(.*?)\s*```',raw,re.S);raw=fence.group(1) if fence else raw
   try:
    d=json.loads(raw[raw.find('{'):raw.rfind('}')+1]);missing=[k for k in ['evidence_support','reasoning_support'] if k not in d]
   except Exception:missing=['invalid_json']
   if missing:defaults.append({'file':str(f.relative_to(ROOT)),'defaulted':missing})
quote_audit=[]
for f in (ROOT/'evaluation').glob('judge*/*/PP*.json'):
 e=json.loads(f.read_text())
 if e.get('status')!='ok':continue
 g=json.loads((ROOT/'generation'/e['method']/(e['id']+'.json')).read_text())
 for o in e['opinions']:
  k=e['permutation'][o['prediction_index']];candidate=g['opinions'][k]['claim']+' '+g['opinions'][k]['reasoning']
  for d,r in o['rationales'].items():
   quote=str(r.get('quote','')).strip()
   if not quote or quote not in candidate:quote_audit.append({'file':str(f.relative_to(ROOT)),'opinion_index':k,'dimension':d,'status':'empty_quote' if not quote else 'not_literal_substring','quote':quote})
save(ROOT/'analysis/judge_quote_audit.json',quote_audit)
result={'hash_checks':checks,'external_quote_flags':len(quote_audit),'all_frozen_hashes_match':all(x['match'] for x in checks),'call_counts':counts,'native_internal_judge_default_paths':defaults,'length_terminated_calls':truncated,'transport_429_logged':len((ROOT/'logs/transport_recovery.jsonl').read_text().splitlines()) if (ROOT/'logs/transport_recovery.jsonl').exists() else 0}
save(ROOT/'analysis/audit.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ['hash_checks','call_counts']},ensure_ascii=False,indent=2))
