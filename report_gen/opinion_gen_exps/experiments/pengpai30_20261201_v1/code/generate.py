import argparse,concurrent.futures,json,os,sys,time,traceback
from dataclasses import asdict
from common import ROOT,CFG,Client,parse,readl,save,digest
sys.path.insert(0,str(ROOT/'source/project'))
from modules.agentic_report.workflow import run_agentic_report_game
from modules.agentic_report.roles import PROPOSING_ROLES
SYSTEM='你是严谨的中文观点作者。仅依据给定材料讨论，区分事实、规则和建议，避免编造数据或效果。'
def validate_opinions(d):
 a=d.get('opinions')
 if not isinstance(a,list) or any(not isinstance(x,dict) for x in a):raise ValueError('Invalid opinions array')
 return [{'claim':str(x.get('claim','')),'reasoning':str(x.get('reasoning','')),'evidence_ids':x.get('evidence_ids',[]) if isinstance(x.get('evidence_ids',[]),list) else []} for x in a]
def baseline(task,method,c):
 evidence='\n\n'.join(f'[{p["id"]}] {p["text"]}' for p in task['evidence'])
 shared=f'情境日期：{task["scenario_date"]}\n问题：{task["question"]}\n\n证据：\n{evidence}\n'
 requirement='基于材料提出3—4条不重复的观点，每条标题10—20字，解释50—150字；证据不足允许少提。每条至少引用一个材料ID。事实不能超出材料，建议和推论要明确区分。只返回JSON：{"opinions":[{"claim":"标题","reasoning":"解释","evidence_ids":["材料ID"]}]}。'
 if method=='B0':return validate_opinions(parse(c.chat(shared+requirement,.3,SYSTEM)))
 if method=='B1':
  draft=c.chat(shared+requirement,.3,SYSTEM)
  for k in range(CFG['self_revision_rounds']):
   feedback=c.chat(shared+'\n检查以下草稿的问题相关性、事实依据、逻辑、视角重复、关键条件及输出要求。指出具体问题和修改建议，不编造事实。\n草稿：'+draft,.3,SYSTEM)
   draft=c.chat(shared+'\n根据反馈修订草稿。\n草稿：'+draft+'\n反馈：'+feedback+'\n'+requirement,.3,SYSTEM)
  return validate_opinions(parse(draft))
 if method=='B2':
  contributions=[]
  for role in PROPOSING_ROLES:
   contributions.append(c.chat(shared+f'\n你是{role["name"]}，目标：{role["goal"]}\n独立提出一条主张和50—150字理由，引用材料ID；不适合该视角时说明证据不足，不强行套用。',.3,role['system_message']))
  raw=c.chat(shared+'\n整合以下五个独立专家贡献，取相关、有依据的内容并合并重复，不添加无依据事实。\n'+'\n'.join(contributions)+'\n'+requirement,.3,SYSTEM)
  return validate_opinions(parse(raw))
 raise ValueError(method)
def main():
 p=argparse.ArgumentParser();p.add_argument('--split',choices=['dev','test','all'],default='all');p.add_argument('--methods',nargs='+',default=CFG['methods']);a=p.parse_args()
 tasks=readl(ROOT/'data/inputs.jsonl');native={r['id']:r['native_input'] for r in readl(ROOT/'data/native_inputs.jsonl')}
 if a.split!='all':tasks=[r for r in tasks if r['id'] in CFG[a.split+'_ids']]
 # Run development IDs first. Test outputs remain sealed from optimization inspection.
 tasks.sort(key=lambda r:(r['id'] not in CFG['dev_ids'],r['id']))
 freeze={'config':digest(CFG),'code':{str(f.relative_to(ROOT)):digest(f.read_text()) for f in (ROOT/'code').glob('*.py') if f.name in ['common.py','generate.py']}}
 fp=ROOT/'generation/frozen.json'
 if fp.exists() and json.loads(fp.read_text())!=freeze:raise RuntimeError('Generation code/config changed: new run required')
 save(fp,freeze)
 planned=[(t,m) for t in tasks for m in a.methods]
 def worker(pair):
  t,m=pair;dest=ROOT/'generation'/m/(t['id']+'.json')
  if dest.exists():return json.loads(dest.read_text())
  start=time.monotonic();c=Client(ROOT/'generation'/m/'traces'/t['id']);result={'id':t['id'],'method':m,'split':'dev' if t['id'] in CFG['dev_ids'] else 'test','status':'failed','opinions':[]}
  try:
   if m=='Ours_native':
    r=run_agentic_report_game(**native[t['id']],llm=c,debate_rounds=CFG['debate_rounds'])
    result['native_result']=asdict(r);result['opinions']=[{'claim':x.title,'reasoning':x.explanation,'evidence_ids':[e.paragraph_id for e in x.evidence_refs],'role':x.role,'confidence':x.confidence,'stance':x.stance} for x in r.claims]
   else:result['opinions']=baseline(t,m,c)
   result['status']='ok'
  except Exception as e:result['error']=type(e).__name__+': '+str(e)[:250];traceback.print_exc()
  result['elapsed_seconds']=time.monotonic()-start;result['cost']=c.cost();save(dest,result)
  print('FINISHED',m,t['id'],result['status'],'N',len(result['opinions']),flush=True);return result
 with concurrent.futures.ThreadPoolExecutor(max_workers=CFG['generation_task_workers']) as pool:
  for i,f in enumerate(concurrent.futures.as_completed([pool.submit(worker,x) for x in planned]),1):
   f.result();save(ROOT/'generation/progress.json',{'completed_this_invocation':i,'planned':len(planned),'updated_at':time.strftime('%Y-%m-%dT%H:%M:%S%z')})
 print('GENERATION_COMPLETE',flush=True)
if __name__=='__main__':main()
