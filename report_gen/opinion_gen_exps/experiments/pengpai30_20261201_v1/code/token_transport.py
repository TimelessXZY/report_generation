"""Shared rolling token reservations; payload and model execution are unchanged."""
import fcntl,hashlib,json,os,time,uuid
from common import ROOT

def alive(pid):
 try:os.kill(pid,0);return True
 except ProcessLookupError:return False

def transact(model,operation):
 name=model.replace('/','_');gate=ROOT/'logs'/('token_budget_'+name+'.lock');path=gate.with_suffix('.json')
 with gate.open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  now=time.time()
  if path.exists():state=json.loads(path.read_text())
  else:state={'events':[{'id':'restart_guard','t':now,'tokens':15000,'pending':False}],'budget':45000,'cooldown':0,'last429':0}
  for e in state['events']:
   if e.get('pending') and (not alive(e['pid']) or now-e['t']>300):e['pending']=False
  state['events']=[e for e in state['events'] if e.get('pending') or now-e['t']<60]
  if now-state['last429']>300:state['budget']=45000
  state['waiters']=[w for w in state.get('waiters',[]) if alive(w['pid']) and now-w['created']<900]
  result=operation(state,now);path.write_text(json.dumps(state));return result

def wrap(original):
 def post(*args,**kwargs):
  payload=kwargs.get('json',{});model=payload.get('model','unknown')
  estimate=int(sum(len(x.get('content','').encode('utf8')) for x in payload.get('messages',[]))/2.5)+min(payload.get('max_tokens',4096),2048)+80
  signature=hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
  for retry in range(9):
   rid=uuid.uuid4().hex
   def reserve(state,now):
    if not any(w['id']==rid for w in state['waiters']):state['waiters'].append({'id':rid,'created':now,'pid':os.getpid()})
    used=sum(e['tokens'] for e in state['events']);pending=sum(bool(e.get('pending')) for e in state['events'])
    if state['waiters'][0]['id']!=rid:return False
    if now<state['cooldown'] or pending>=8 or used+estimate>state['budget']:return False
    state['waiters'].pop(0)
    state['events'].append({'id':rid,'t':now,'tokens':estimate,'pending':True,'pid':os.getpid()});return True
   while not transact(model,reserve):time.sleep(1)
   started=time.time();error=None;r=None
   try:r=original(*args,**kwargs)
   except Exception as exc:error=exc
   tokens=0
   if r is not None and r.ok:
    try:tokens=r.json().get('usage',{}).get('total_tokens',estimate)
    except Exception:tokens=estimate
   elif error is not None:tokens=estimate
   limited=r is not None and r.status_code==429
   def release(state,now):
    for e in state['events']:
     if e['id']==rid:e['pending']=False;e['tokens']=tokens;e['t']=now
    if limited:
     state['last429']=now;state['budget']=max(25000,int(state['budget']*.9));state['cooldown']=max(state['cooldown'],now+min(30*(retry+1),120))
   transact(model,release)
   rec={'id':rid,'model':model,'payload_sha256':signature,'started_at':started,'elapsed_seconds':time.time()-started,'estimated_reservation':estimate,'used_tokens':tokens,'status':r.status_code if r is not None else 'transport_error'}
   with (ROOT/'logs/token_transport.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
   if error is not None:raise error
   if not limited:return r
   rec={'time':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'model':model,'status':429,'retry':retry+1,'body':r.text[:700],'delay':min(30*(retry+1),120),'mode':'token_reservation'}
   with (ROOT/'logs/transport_recovery.jsonl').open('a') as f:f.write(json.dumps(rec,ensure_ascii=False)+'\n')
   print('TOKEN_RATE_LIMIT',model,'retry',retry+1,flush=True)
  return r
 return post
