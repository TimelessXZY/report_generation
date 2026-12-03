"""Frozen v2 pipeline plus final evidence audit and revision (two logical calls)."""
import argparse,concurrent.futures,json,time,traceback
from pathlib import Path
from common import ROOT,CFG,Client,readl,save,digest,parse
SYSTEM='你是严谨的中文观点作者。仅依据给定材料讨论，区分事实、规则和建议，避免编造数据或效果。'
def main():
 p=argparse.ArgumentParser();p.add_argument('--split',choices=['dev','test','all'],default='dev');a=p.parse_args();ids=CFG['dataset_ids'] if a.split=='all' else CFG[a.split+'_ids'];tasks=[t for t in readl(ROOT/'data/inputs.jsonl') if t['id'] in ids]
 freeze={'code':digest(Path(__file__).read_text()),'config':digest(CFG),'v2_manifest':digest(json.loads((ROOT/'config/improved_v2.json').read_text()))};fp=ROOT/'generation/Ours_v3/frozen.json'
 if fp.exists() and json.loads(fp.read_text())!=freeze:raise RuntimeError('Frozen v3 mismatch')
 save(fp,freeze)
 def work(t):
  q=t['id'];dest=ROOT/'generation/Ours_v3'/(q+'.json')
  if dest.exists():return
  basefile=ROOT/'generation/Ours_v2'/(q+'.json')
  while not basefile.exists():time.sleep(5)
  base=json.loads(basefile.read_text());c=Client(ROOT/'generation/Ours_v3/traces'/q);start=time.monotonic();d={'id':q,'method':'Ours_v3','split':'dev' if q in CFG['dev_ids'] else 'test','status':'failed','opinions':[],'base_artifact':str(basefile.relative_to(ROOT)),'base_artifact_digest':digest(base)}
  try:
   if base['status']!='ok':raise RuntimeError('Failed v2 prefix')
   draft=[{k:o[k] for k in ['claim','reasoning','evidence_ids']} for o in base['opinions']]
   if draft:
    context='\n'.join('['+e['id']+'] '+e['text'] for e in t['evidence']);shared=f"情境日期：{t['scenario_date']}\n问题：{t['question']}\n事实材料：\n{context}\n原有多视角草稿：\n{json.dumps(draft,ensure_ascii=False)}"
    feedback=c.chat(shared+'''\n逐条复核草稿，给出具体修改指令：
1. 主张是否直接回答问题，是否强套不相关的宏观/产业/安全视角？偏题时围绕该条最接近材料的核心判断改写。
2. 每个事实、数字、已有效果是否真由所引材料支持？明确区分制度规定、已发生事实和预测。逐项指出无依据的断言；不能仅凭常识补事实。
3. 理由是否说清具体机制，是否把建议说成必然有效？给出一条与该主张实质相关的条件、例外或代价；没有额外权衡必要时保持适当克制，不虚构风险。
4. 保留原有不同核心判断，不能把所有观点改成同一句口号，不能只换角色标签；表达应让普通读者直接理解。
对每条列出应保留的核心、应删改的断言、可使用的材料ID和一条关键边界。只输出修改意见，不另造新的事实。''',.3,SYSTEM)
    raw=c.chat(shared+'\n复核意见：\n'+feedback+'''\n根据复核意见改写最终观点：每条主张与理由一致，紧扣题目；所有确定性事实都必须能由材料支持，预测须限定，建议须写清责任主体和适用条件。保留各条不同的核心判断，删去无依据效果和跑题内容，不增加事实。避免逐字复述条款而不解释意义。
输出3—4条；证据不足可少提。标题10—20字，理由50—150字，至少引用一个真实存在且相关的材料ID。只输出JSON：{"opinions":[{"claim":"标题","reasoning":"解释","evidence_ids":["材料ID"]}]}。''',.2,SYSTEM)
    arr=parse(raw).get('opinions')
    if not isinstance(arr,list) or any(not isinstance(x,dict) for x in arr):raise ValueError('Invalid opinions array')
    d['opinions']=[{'claim':str(o.get('claim','')),'reasoning':str(o.get('reasoning','')),'evidence_ids':o.get('evidence_ids',[]) if isinstance(o.get('evidence_ids',[]),list) else []} for o in arr]
   d['status']='ok'
  except Exception as e:d['error']=type(e).__name__+': '+str(e)[:200];traceback.print_exc()
  added=c.cost();d['incremental_cost']=added;d['cost']={k:base.get('cost',{}).get(k,0)+v for k,v in added.items()};d['elapsed_seconds']=base.get('elapsed_seconds',0)+time.monotonic()-start;save(dest,d);print('FINISHED Ours_v3',q,d['status'],len(d['opinions']),flush=True)
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(work,tasks))
 print('V3_GENERATION_COMPLETE',flush=True)
if __name__=='__main__':main()
