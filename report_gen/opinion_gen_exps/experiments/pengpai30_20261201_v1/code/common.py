import hashlib,importlib.util,json,os,threading,time
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parents[1];CFG=json.loads((ROOT/'config/experiment.json').read_text())
SEM=threading.BoundedSemaphore(CFG['max_inflight_requests']); LOCK=threading.Lock()
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
def readl(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def credentials():
 s=importlib.util.spec_from_file_location('runtime_credentials','/home/admin2024/repos/xzy_ReportGenerate/webapp/config.py');c=importlib.util.module_from_spec(s);s.loader.exec_module(c)
 return c.LLM_API_KEY
KEY=credentials()
def parse(s):
 s=s.strip();start=s.find('{');end=s.rfind('}')
 if start<0 or end<start:raise ValueError('No JSON object')
 return json.loads(s[start:end+1])
class Client:
 def __init__(self,path,model=None):self.path=Path(path);self.path.mkdir(parents=True,exist_ok=True);self.model=model or CFG['generator_model'];self.used=[];self.lock=threading.Lock()
 def chat(self,text,temperature=.3,system_message=None,max_tokens=None):
  messages=([{'role':'system','content':system_message}] if system_message else [])+[{'role':'user','content':text}]
  payload={'model':self.model,'messages':messages,'temperature':temperature,'max_tokens':max_tokens or CFG['max_tokens_per_call'],'seed':CFG['seed']}
  h=digest(payload);dest=self.path/(h+'.json')
  with self.lock:self.used.append(h)
  if dest.exists():
   old=json.loads(dest.read_text())
   if old.get('status')=='ok':return old['response']['choices'][0]['message']['content'] or ''
  attempts=[]
  for n in range(CFG['max_transport_attempts']):
   start=time.monotonic()
   try:
    with SEM:r=requests.post(CFG['endpoint']+'/chat/completions',headers={'Authorization':'Bearer '+KEY},json=payload,timeout=CFG['timeout_seconds'])
    elapsed=time.monotonic()-start
    if not r.ok:
     try:code=r.json().get('code',r.status_code)
     except Exception:code=r.status_code
     raise RuntimeError(f'HTTP {r.status_code}; provider_code={code}')
    response=r.json();content=response['choices'][0]['message'].get('content')
    if not content:raise ValueError('Empty content')
    rec={'status':'ok','request':payload,'response':response,'attempts':attempts,'elapsed_seconds':elapsed,'finished_at':time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    save(dest,rec);return content
   except Exception as e:
    attempts.append({'attempt':n+1,'error':type(e).__name__+': '+str(e)[:180],'elapsed_seconds':time.monotonic()-start})
    save(dest,{'status':'failed','request':payload,'attempts':attempts})
    if n+1<CFG['max_transport_attempts']:time.sleep(min(2**n,4))
  raise RuntimeError(f'Call failed after {len(attempts)} attempts; trace={h}')
 def cost(self):
  calls=[json.loads((self.path/(h+'.json')).read_text()) for h in set(self.used) if (self.path/(h+'.json')).exists()]
  return {'calls':len(calls),'prompt_tokens':sum(x.get('response',{}).get('usage',{}).get('prompt_tokens',0) for x in calls),'completion_tokens':sum(x.get('response',{}).get('usage',{}).get('completion_tokens',0) for x in calls),'request_seconds':sum(x.get('elapsed_seconds',0) for x in calls),'transport_retries':sum(len(x.get('attempts',[])) for x in calls),'length_finishes':sum(x.get('response',{}).get('choices',[{}])[0].get('finish_reason')=='length' for x in calls)}
