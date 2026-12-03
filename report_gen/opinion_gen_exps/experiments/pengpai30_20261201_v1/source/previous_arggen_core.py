"""Reference-free experiment A adaptation of xzy_ReportGenerate/agentic_report."""
import hashlib,json,re,time,math
from pathlib import Path

ROLES={
 'regional_expert':'Historical institutions, structural constraints, local context and path dependence.',
 'political_expert':'Governance, implementation feasibility and institutional accountability.',
 'economic_expert':'Incentives, opportunity costs, productivity and distributional consequences.',
 'security_expert':'Risk, resilience, strategic interests and unintended consequences.',
 'social_culture_expert':'Social trust, rights, cultural context and effects on communities.'}
SYSTEM='You are a careful English argument writer. Follow the original task stance and constraints. Do not invent statistics, studies, quotes or citations. An input argument is a claim to address, not verified evidence.'

def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def task_input(row):
    text=row['instruction']; arg=row.get('input_argument','')
    return text+ ('\n\nInput argument:\n'+arg if arg and arg not in text else '')
def words(text):return len(re.findall(r"\b\w+(?:['’\-]\w+)*\b",text,flags=re.UNICODE))
def limits(text):
    m=re.search(r'(150|250)\s*(?:[-–—]|and|to)\s*(200|300)',text)
    if not m:return None
    return tuple(map(int,m.groups()))
def parse_json(s):
    s=re.sub(r'^```(?:json)?\s*|\s*```$','',s.strip())
    return json.loads(s)
def similarity(a,b):
    def grams(t):
        w=re.findall('[a-z]+',t.lower());return set(zip(w,w[1:]))
    x,y=grams(a),grams(b)
    return len(x&y)/len(x|y) if x|y else 0

def select(claims,scores):
    # Keep all five eligible roles, remove lexical duplicates. Conditional rescue <=2.
    ranked=sorted(range(len(claims)),key=lambda i:(-scores[i],i))
    selected=[];conditional=0
    for i in ranked:
        if scores[i]<.4:continue
        if scores[i]<.55:
            if conditional>=2:continue
            conditional+=1
        if any(similarity(claims[i],claims[j])>=.45 for j in selected):continue
        selected.append(i)
    return selected

class LocalLLM:
    def __init__(self,config):
        import torch
        from transformers import AutoTokenizer,AutoModelForCausalLM
        self.torch=torch;self.config=config
        torch.set_num_threads(8)
        self.tok=AutoTokenizer.from_pretrained(config['model'],local_files_only=True,padding_side='left')
        self.model=AutoModelForCausalLM.from_pretrained(config['model'],local_files_only=True,torch_dtype=torch.bfloat16,device_map='cuda',attn_implementation='sdpa').eval()
    def batch(self,prompts,cap,temperature,seed):
        self.torch.manual_seed(seed)
        def system_for(p):
            if self.config.get('system_length') and 'Write only the final English argument' in p and limits(p):
                lo,hi=limits(p)
                return SYSTEM+f' You MUST write a complete essay of {lo}-{hi} words, targeting {(lo+hi)//2}. Use {3 if lo==150 else 5} paragraphs of 55-60 words. Original task formatting overrides this suggested paragraph structure. A short answer is unacceptable. Give developed explanations, examples, and a rebuttal as appropriate to the requested style.'
            return SYSTEM
        texts=[self.tok.apply_chat_template([{'role':'system','content':system_for(p)},{'role':'user','content':p}],tokenize=False,add_generation_prompt=True) for p in prompts]
        ins=self.tok(texts,return_tensors='pt',padding=True).to('cuda')
        if ins.input_ids.shape[1]+cap>self.config['context_limit']:raise ValueError('Context limit exceeded; no silent truncation')
        start=time.monotonic()
        with self.torch.inference_mode():
            out=self.model.generate(**ins,max_new_tokens=cap,do_sample=True,temperature=temperature,top_p=.9,top_k=20,repetition_penalty=1.05,pad_token_id=self.tok.pad_token_id)
        elapsed=time.monotonic()-start;results=[]
        for i,t in enumerate(out[:,ins.input_ids.shape[1]:]):
            ids=t.tolist();eos=self.model.generation_config.eos_token_id
            eos=eos if isinstance(eos,list) else [eos]
            stops=[j for j,n in enumerate(ids) if n in eos]
            if stops:ids=ids[:stops[0]+1]
            results.append({'system_prompt':system_for(prompts[i]),'text':self.tok.decode(ids,skip_special_tokens=True).strip(),'prompt_tokens':int(ins.attention_mask[i].sum()),'completion_tokens':len(ids),'seconds_allocated':elapsed/len(prompts),'hit_token_limit':len(ids)>=cap})
        return results

class Pipeline:
    def __init__(self,llm,config,trace_path,key):
        self.llm=llm;self.cfg=config;self.path=Path(trace_path);self.key=key;self.trace=[]
        if self.path.exists():self.trace=[json.loads(l) for l in self.path.read_text().splitlines()]
        self.cursor=0
    def call(self,stage,prompts,cap,temp=.3):
        seed=int(digest([self.cfg['seed'],self.key,stage])[:8],16)%2147483647
        signature=digest([stage,prompts,cap,temp,seed])
        if self.cursor<len(self.trace):
            record=self.trace[self.cursor]
            if record['signature']!=signature:raise ValueError('Trace/config mismatch')
        else:
            result=self.llm.batch(prompts,cap,temp,seed)
            record={'stage':stage,'signature':signature,'seed':seed,'temperature':temp,'max_new_tokens':cap,'prompts':prompts,'responses':result}
            with self.path.open('a') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n');f.flush()
            self.trace.append(record)
            print(self.key,stage,[r['completion_tokens'] for r in result],flush=True)
        self.cursor+=1
        return [r['text'] for r in record['responses']]
    def run(self,row,method):
        task=task_input(row);cap=self.cfg['final_tokens'];ic=self.cfg['claim_tokens'];rc=self.cfg['review_tokens']
        base=f'Original task:\n{task}\n\n'
        final='Write only the final English argument, without a title, analysis, role labels or word-count note. Meet every original requirement.'
        if self.cfg.get('length_hint') and limits(task):
            lo,hi=limits(task);final+=f' REQUIRED LENGTH: {lo}-{hi} words. Aim for {(lo+hi)//2} words in {3 if lo==150 else 5} substantial paragraphs of about 55-60 words each. Develop reasons with explanations and examples rather than a short summary. Count hyphenated compounds as one word. Before ending, ensure the total is within the required range.'
        if method=='B0':return self.call('direct',[base+final],cap)[0],{}
        if method=='B1':
            draft=self.call('draft',[base+final],cap)[0]
            for k in range(self.cfg['self_revision_rounds']):
                feedback=self.call(f'self_check_{k}',[base+f'The draft has {words(draft)} words; the required range is {limits(task)}. Check this draft for all task constraints, unsupported factual claims, logical gaps and word count. Give actionable feedback in at most 120 words:\n'+draft],rc)[0]
                draft=self.call(f'self_revision_{k}',[base+'Revise the draft using the feedback.\nDraft:\n'+draft+'\nFeedback:\n'+feedback+'\n'+final],cap)[0]
            return draft,{}
        claims=self.call('roles',[base+f'You are the {role}. Focus: {goal}\nPropose one concise, reasoned contribution (70-100 words) for the requested stance. Explain a causal mechanism and a limitation. Do not force an irrelevant perspective. Output prose only.' for role,goal in ROLES.items()],ic)
        initial=list(claims);challenges=[]
        if method not in ('B2','no_debate'):
            for k in range(2):
                joined='\n'.join(f'[{i}] {c}' for i,c in enumerate(claims))
                challenges=self.call(f'challenge_{k}',[base+f'Act as {role}. Examine ALL numbered candidate claims, identify specific weaknesses by ID. Write exactly one short sentence per candidate, at most 120 words total.\n'+joined for role in ('a skeptical challenger checking reasoning and unsupported assertions','a policy reviewer checking feasibility, relevance and original task compliance')],rc)
                claims=self.call(f'revision_{k}',[base+f'As coordinator revise candidate [{i}] in 70-100 words, addressing relevant challenges while preserving its expert perspective and requested stance. Return only its revised contribution.\nCandidate:\n'+c+'\nChallenges:\n'+'\n'.join(challenges) for i,c in enumerate(claims)],ic)
        scores=[1.]*len(claims);judgments=[]
        if method not in ('B2','no_judge'):
            # Two independent perspectives; no judge sees the other's result.
            prompts=[base+f'Act as an independent {perspective} internal judge of this candidate, NOT the finished article. Evaluate reasoning strength and contribution to original task compliance; ignore final length because this is a partial argument. No evidence corpus is provided; do not claim factual verification. Allocate 10 points between support and challenge for each dimension. Return ONLY JSON with numeric keys reasoning_support, reasoning_challenge, instruction_support, instruction_challenge and a short issues string. Each pair must sum to 10.\nCandidate:\n'+c+'\nChallenges:\n'+'\n'.join(challenges) for c in claims for perspective in ('supportive','skeptical')]
            raw=self.call('dual_judges',prompts,self.cfg['judge_tokens'],.1)
            for i in range(len(claims)):
                pair=[]
                for s in raw[2*i:2*i+2]:
                    d=parse_json(s)
                    for dimension in ('reasoning','instruction'):
                        a,b=[d[dimension+'_'+suffix] for suffix in ('support','challenge')]
                        if not all(isinstance(n,(int,float)) and math.isfinite(n) and 0<=n<=10 for n in (a,b)) or abs(a+b-10)>.1:raise ValueError('Invalid zero-sum judge score')
                    pair.append(d)
                scores[i]=sum(d[k] for d in pair for k in ('reasoning_support','instruction_support'))/40
                judgments.append(pair)
        chosen=list(range(len(claims))) if method in ('B2','no_selection') else select(claims,scores)
        notes='\n\n'.join(claims[i] for i in chosen)
        if not chosen:notes='No candidate passed review. Construct a cautious argument directly from the original task without resurrecting rejected candidates.'
        answer=self.call('integrate',[base+'Integrate these candidate contributions into one coherent argument; use only relevant content and avoid repetition. The original task takes priority over candidate suggestions.\nContributions:\n'+notes+'\n\n'+final],cap)[0]
        return answer,{'roles':list(ROLES),'initial_claims':initial,'revised_claims':claims,'internal_scores':scores,'internal_judgments':judgments,'selected_indices':chosen,'rejected_indices':[i for i in range(len(claims)) if i not in chosen]}
