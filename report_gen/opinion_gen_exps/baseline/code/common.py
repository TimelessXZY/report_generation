"""Per-run, per-occurrence caching: identical candidate prompts are independent draws."""
import hashlib,importlib.util,json,os,threading,time
from pathlib import Path
import requests
BASE=Path(__file__).resolve().parents[1]
ROOT=Path(os.environ.get('BASELINE_RUN_ROOT',BASE/'runs/natural_r1'))
CFG=json.loads((ROOT/'config/experiment.json').read_text())
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
def readl(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.{os.getpid()}.{threading.get_ident()}.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def credentials():
 # Use the project's runtime credential helper without importing its modules package:
 # importing production 'modules' here would shadow the frozen workflow later.
 helper=Path('/home/admin2024/repos/xzy_ReportGenerate/modules/runtime_secrets.py')
 if helper.exists():
  s=importlib.util.spec_from_file_location('isolated_runtime_secrets',helper);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
  return next((os.environ[k].strip() for k in ['RG_LLM_API_KEY','RG_REPORT_LLM_API_KEY','RG_STYLE_LLM_API_KEY'] if os.environ.get(k,'').strip()),m.get_api_key('default'))
 s=importlib.util.spec_from_file_location('runtime_credentials','/home/admin2024/repos/xzy_ReportGenerate/webapp/config.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m.LLM_API_KEY
KEY=credentials()
def parse(s):
 start=s.find('{');end=s.rfind('}')
 if start<0 or end<start:raise ValueError('No JSON object')
 return json.loads(s[start:end+1])
from token_transport import wrap
POST=wrap(requests.post)
class Client:
 def __init__(self,path,model=None):
  self.path=Path(path);self.path.mkdir(parents=True,exist_ok=True);self.model=model or CFG['generator_model'];self.used=[];self.lock=threading.Lock();self.occurrences={}
 def chat(self,text,temperature=.3,system_message=None,max_tokens=None):
  messages=([{'role':'system','content':system_message}] if system_message else [])+[{'role':'user','content':text}]
  base={'model':self.model,'messages':messages,'temperature':temperature,'max_tokens':max_tokens or CFG['max_tokens_per_call']}
  sig=digest(base)
  with self.lock:
   occurrence=self.occurrences.get(sig,0);self.occurrences[sig]=occurrence+1
  seed=(CFG['seed']+int(digest([str(self.path.relative_to(ROOT)),sig,occurrence])[:8],16))%(2**31)
  payload={**base,'seed':seed};h=digest([CFG['run_id'],occurrence,payload]);dest=self.path/(h+'.json')
  with self.lock:self.used.append(h)
  if dest.exists():
   old=json.loads(dest.read_text())
   if old.get('status')=='ok':return old['response']['choices'][0]['message']['content'] or ''
  attempts=[]
  for n in range(CFG['max_transport_attempts']):
   start=time.monotonic()
   try:
    r=POST(CFG['endpoint']+'/chat/completions',headers={'Authorization':'Bearer '+KEY},json=payload,timeout=CFG['timeout_seconds'])
    if not r.ok:raise RuntimeError(f'HTTP {r.status_code}')
    response=r.json();content=response['choices'][0]['message'].get('content')
    if not content:raise ValueError('Empty content')
    save(dest,{'status':'ok','run_id':CFG['run_id'],'occurrence':occurrence,'request':payload,'response':response,'attempts':attempts,'elapsed_seconds':time.monotonic()-start,'finished_at':time.strftime('%Y-%m-%dT%H:%M:%S%z')});return content
   except Exception as e:
    attempts.append({'attempt':n+1,'error':type(e).__name__+': '+str(e)[:100],'elapsed_seconds':time.monotonic()-start});save(dest,{'status':'failed','request':payload,'attempts':attempts})
    if n+1<CFG['max_transport_attempts']:time.sleep(min(2**n,4))
  raise RuntimeError('Call failed after transport retries')
 def cost(self):
  calls=[json.loads((self.path/(h+'.json')).read_text()) for h in set(self.used) if (self.path/(h+'.json')).exists()]
  return {'calls':len(calls),'prompt_tokens':sum(x.get('response',{}).get('usage',{}).get('prompt_tokens',0) for x in calls),'completion_tokens':sum(x.get('response',{}).get('usage',{}).get('completion_tokens',0) for x in calls),'request_seconds':sum(x.get('elapsed_seconds',0) for x in calls),'transport_retries':sum(len(x.get('attempts',[])) for x in calls),'length_finishes':sum(x.get('response',{}).get('choices',[{}])[0].get('finish_reason')=='length' for x in calls)}
