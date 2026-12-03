"""Task adaptation of pinned upstream control flow; not original benchmark reproduction."""
import ast,concurrent.futures,random,re,threading,types
from common import BASE,CFG,parse,digest
SYSTEM='你是严谨的中文观点作者。仅依据给定材料讨论，区分事实、规则和建议，避免编造数据或效果。'
REQUIREMENT='基于材料提出3—4条不重复的观点，每条标题10—20字，解释50—150字；证据不足允许少提。每条至少引用一个材料ID。事实不能超出材料，建议和推论要明确区分。只返回JSON：{"opinions":[{"claim":"标题","reasoning":"解释","evidence_ids":["材料ID"]}]}。'
def query(task):return f'情境日期：{task["scenario_date"]}\n问题：{task["question"]}\n\n证据：\n'+'\n\n'.join(f'[{p["id"]}] {p["text"]}' for p in task['evidence'])+'\n'+REQUIREMENT

def opinions(text):
 a=parse(text).get('opinions')
 if not isinstance(a,list):raise ValueError('opinions must be array')
 for o in a:
  if not isinstance(o,dict) or not isinstance(o.get('claim'),str) or not isinstance(o.get('reasoning'),str) or not isinstance(o.get('evidence_ids'),list):raise ValueError('invalid opinion fields')
 return [{k:o[k] for k in ['claim','reasoning','evidence_ids']} for o in a]

_EMBED=None
_LOCK=threading.Lock()
def embedding():
 global _EMBED
 with _LOCK:
  if _EMBED is None:
   from sentence_transformers import SentenceTransformer
   _EMBED=SentenceTransformer(CFG['embedding'],device='cuda');_EMBED.max_seq_length=512
 return _EMBED,_LOCK

# Load only the upstream class AST: bypass environment-specific MAD transport,
# retain every prompt and every session algorithm method byte-for-byte in AST.
def upstream_class(method,seed):
 import torch
 paths={'P1':('cw_som','CW_SoM'),'P2':('cw_mad_heto_persona','CW_MAD_Heto_Persona'),'P3':('cw_mad_cognitive','CW_MAD_Cognitive')}
 folder,name=paths[method];p=BASE/'upstream/Creative-MAD/methods'/folder/(folder+'_main.py')
 tree=ast.parse(p.read_text());node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==name)
 scope={'MAD':object,'concurrent':concurrent,'random':random.Random(seed),'re':re,'torch':torch}
 exec(compile(ast.Module(body=[node],type_ignores=[]),str(p),'exec'),scope)
 return scope[name]

def creative(task,method,client):
 seed=CFG['seed']+int(digest(task['id'])[:8],16);cls=upstream_class(method,seed);obj=object.__new__(cls)
 obj.num_agents=CFG['agents'];obj.num_rounds=CFG['rounds'];obj.num_generations=1;obj.save_debate_result=True;obj.top_k_distant=CFG['distant_peers'];obj.method_config={}
 calls=[];lock=threading.Lock()
 def call(prompt=None,system_prompt=None,multimodal_content=None,num_generations=1,temperature=None,**kw):
  def one(i):
   out=client.chat(prompt,.3 if temperature is None else temperature,system_prompt or SYSTEM)
   with lock:calls.append({'prompt':prompt,'system':system_prompt,'raw':out})
   return out
  if num_generations==1:return [one(0)]
  with concurrent.futures.ThreadPoolExecutor(max_workers=num_generations) as ex:return list(ex.map(one,range(num_generations)))
 obj.call_llm_creativity=call
 if method=='P3':obj._embed_model,obj._embed_lock=embedding()
 if method=='P1':raw=obj._run_single_som_session(query(task),None);snapshots=None
 else:raw,snapshots=obj._run_single_mad_session(query(task),None)
 judges=[c for c in calls if '<winner>' in c['prompt']]
 match=re.search(r'<winner>\s*(\d+)\s*</winner>',judges[-1]['raw'],re.I)
 fallback=not match or not 1<=int(match.group(1))<=obj.num_agents
 return raw,{'snapshots':snapshots,'calls':calls,'winner_fallback':fallback,'selected_raw_exact':raw,'upstream_class':cls.__name__}

# SuperWriter: 2 task-design feedback rounds; outline/check/refine;
# extract paragraph plan; plan/write each paragraph; review/revise each paragraph.
# Opinion objects replace paragraphs; no 400-character rejection for a short task.
def superwriter(task,client):
 q=query(task).replace(REQUIREMENT, REQUIREMENT.split('只返回JSON')[0]);trace=[]
 def call(stage,text):
  raw=client.chat(q+'\n\n当前处于写作流程的中间或最终步骤，只按本步骤指定格式回答。观点对象字段为claim（标题）、reasoning（理由）、evidence_ids（材料ID数组）。\n'+text,.3,SYSTEM);trace.append({'stage':stage,'raw':raw});return raw
 def single_opinion(raw,stage,target):
  arr=opinions(raw)
  if len(arr)!=1:
   raw=call(stage+'_cardinality_repair','上次回复未遵守本步骤只写一条观点的要求。仅修正输出粒度，围绕下面指定的当前观点归并表述，不增加新事实，不扩展为整份观点集，也不要选择所谓得分最高的观点。仅返回一个opinions元素。当前观点或要点：'+str(target)+'\n上次回复：'+raw)
   arr=opinions(raw)
  if len(arr)!=1:raise ValueError('single-opinion stage still invalid after one cardinality repair')
  return arr[0]
 design=call('task_design','作为专业作家，设计写作目的、核心要点、结构、风格和证据安排。当前是短观点集而非长文，无需叙事情节。只给任务设计。')
 for i in range(2):
  feedback=call(f'design_check_{i}','审查任务设计，提出至少3个具体问题与改进建议，检查是否满足用户需求。设计：'+design)
  design=call(f'design_refine_{i}','根据反馈修订任务设计。原设计：'+design+'\n反馈：'+feedback)
 outline=call('outline','根据任务设计生成观点集大纲，每条说明主张方向、论据ID和字数要求，不超过4条，证据不足允许少提。设计：'+design)
 check=call('outline_check','检查大纲的逻辑、完整性和与任务目标的一致性，指出具体缺口。设计：'+design+'\n大纲：'+outline)
 outline=call('outline_refine','根据反馈修改大纲，只返回新大纲。原大纲：'+outline+'\n反馈：'+check)
 planraw=call('extract_plan','从大纲提取每条观点的写作要点，不添加新观点。只返回JSON：{"paragraphs":[{"content":"描述","word_count":100}]}。大纲：'+outline)
 plans=parse(planraw)['paragraphs']
 if not isinstance(plans,list):raise ValueError('invalid paragraph plan')
 drafts=[]
 for i,p in enumerate(plans):
  thought=call(f'paragraph_plan_{i}','为当前观点给出简短写作计划，考虑目标、逻辑和依据，避免与已有观点重复。大纲：'+outline+'\n已有观点：'+str(drafts)+'\n当前要点：'+str(p))
  raw=call(f'paragraph_write_{i}','根据计划撰写当前这一条观点，返回{"opinions":[一条观点对象]}，不重复写其余观点。计划：'+thought+'\n大纲：'+outline+'\n已有观点：'+str(drafts))
  drafts.append(single_opinion(raw,f'paragraph_write_{i}',p))
 for i in range(len(drafts)):
  feedback=call(f'paragraph_review_{i}',f'审查下列观点集的第{i+1}条，检查依据、逻辑、完整性、与其余观点的关系，只给具体修改建议。观点集：'+str(drafts))
  raw=call(f'paragraph_refine_{i}','按反馈修改当前这一条观点，保持长度，返回{"opinions":[一条观点对象]}。当前观点：'+str(drafts[i])+'\n反馈：'+feedback)
  drafts[i]=single_opinion(raw,f'paragraph_refine_{i}',drafts[i])
 import json
 return json.dumps({'opinions':drafts},ensure_ascii=False),{'stages':trace,'plan':plans}
