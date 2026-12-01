"""Small live API test using the real MultiRoleDebate.propose_claims implementation.
Run: .venv/bin/python -m experiments.expert_memory.experiment
"""
import json
import tempfile
from pathlib import Path
from dataclasses import asdict
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI
from webapp import config
from modules.agentic_report.debate import MultiRoleDebate
from modules.agentic_report.roles import PROPOSING_ROLES
from .core import MemoryStore, RuleAwareLLM
from .demo import seed

RULE='每个观点解释都必须按“事实：”“推断：”“建议：”分别标注三部分，区分证据原文、分析判断和行动建议。观察性相关不能写成已证实的因果；拟议措施不能写成已实现的效果。证据不足时明确说明，不能编造。'
CASES=[
 ('教育数字化','一项观察性调查发现，使用数字学习平台的学校同期考试表现更好。调查未控制家庭收入和学校师资差异。地方部门拟开展教师培训，尚未实施，暂无效果评估。'),
 ('港口绿色转型','港口试点岸电期间，泊位附近空气质量有所改善，但同期船舶靠泊量也发生变化。管理机构计划扩大岸电覆盖，尚未实施扩建。'),
 ('社区养老服务','参与社区日间照料的老人报告较高的生活满意度，但参与者由居民自愿报名，未进行随机分组。街道拟增加服务站点，尚未开始建设。'),
]

class LiveLLM:
    def __init__(self):
        self.client=OpenAI(base_url=config.REPORT_LLM_API_URL,api_key=config.REPORT_LLM_API_KEY,timeout=45,max_retries=0)
    def chat(self,text,temperature=0.3,system_message=None):
        messages=[]
        if system_message: messages.append({'role':'system','content':system_message})
        messages.append({'role':'user','content':text})
        r=self.client.chat.completions.create(model=config.REPORT_LLM_MODEL,messages=messages,temperature=0,max_tokens=1800)
        return r.choices[0].message.content


def run():
    out=Path('reports/validation/expert_memory');out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        store=MemoryStore(Path(tmp)/'test.sqlite3');review=seed(store)
        edits=[dict(id='c1',title='审慎判断人工智能就业影响',explanation='事实：调查发现采用工具与招聘增加同期出现。推断：尚不能识别因果。建议：进一步评估。',evidence_ids=['p1'],reason='不能把相关当因果')]
        store.approve(review['id'],0,edits,'simulated-expert',[dict(key='evidence_reasoning',instruction=RULE,topics=[])])
        # Reopen to demonstrate cross-process persistent retrieval, not an in-memory conversation.
        store=MemoryStore(Path(tmp)/'test.sqlite3')
        def evaluate(task):
            (topic,evidence),mode=task
            rules=store.retrieve(topic) if mode=='memory' else []
            llm=RuleAwareLLM(LiveLLM(),rules)
            try:
                claims=MultiRoleDebate(llm,max_rounds=0).propose_claims(topic,'c0',[{'id':'p1','text':evidence}],roles=[PROPOSING_ROLES[0]])
                if not claims: raise RuntimeError('No valid claims returned')
                return dict(topic=topic,mode=mode,evidence=evidence,rules=[r['id'] for r in rules],claims=[asdict(c) for c in claims],
                    structured_all=all(all(tag in c.explanation for tag in ['事实：','推断：','建议：']) for c in claims),
                    references_valid=all(c.evidence_refs and all(e.paragraph_id=='p1' for e in c.evidence_refs) for c in claims))
            except Exception as e:
                # Avoid logging API endpoints or credentials in exception messages.
                return dict(topic=topic,mode=mode,error=type(e).__name__)
        tasks=[(case,mode) for case in CASES for mode in ['baseline','memory']]
        with ThreadPoolExecutor(max_workers=2) as pool:
            results=list(pool.map(evaluate,tasks))
        summary={mode:dict(successful=sum('error' not in x for x in results if x['mode']==mode),structured_cases=sum(x.get('structured_all',False) for x in results if x['mode']==mode)) for mode in ['baseline','memory']}
        payload=dict(model=config.REPORT_LLM_MODEL,temperature=0,training_example='模拟的人工智能与就业专家修订',rule=RULE,summary=summary,results=results,
            limitation='每条件每主题一次，单角色观点生成；结构遵循与引用存在性可自动检查，语义质量需人工核验。未跑完整检索/写作，不能推断总体错误率下降。')
        (out/'live_results.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2))
        print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':run()
