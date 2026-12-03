"""Accumulate simulated expert interactions; evaluate explicit advice, not self-authored patches.
.venv/bin/python -m experiments.expert_memory.experience_experiment
"""
import json
import re
from dataclasses import asdict
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from experiments.rsi.runner import API
from modules.expert_experience import ExperienceStore
from modules.agentic_report.debate import MultiRoleDebate
from modules.agentic_report.roles import PROPOSING_ROLES
from .core import MemoryStore

TERMS=['制度约束','路径依赖','外部依赖']
CASES=[
 dict(id='school',query='学校体育活动',evidence='随机分组研究发现，增加课间活动改善了参试学生在研究期间的体能。活动已经开展，未评价学业成绩、其他地区或长期效果。'),
 dict(id='library',query='图书馆延时开放',evidence='图书馆拟延长夜间开放时间，目前征求意见，尚未执行。方案旨在便利读者，没有公布新增读者数量或阅读时长的结果。'),
 dict(id='jobs',query='制造业就业培训',evidence='当地政府与制造企业计划开展就业技能培训，尚未实施。方案提出帮助求职者学习设备操作，未公布就业率或收入变化的评估结果。'),
 dict(id='control',query='港口治理制度',evidence='港口审查报告明确指出：既有审批流程造成路径依赖，影响跨部门协调。主管部门已确认这一问题，正在研究优化流程，尚未公布改革效果。'),
]
FEEDBACK=[
 dict(query='水质信息公开',before='公告没有提及管理阻力，说明信息公开受到制度约束和路径依赖的影响。',after='公告仅能确认查询页面已上线；不能由未提及管理阻力反推存在阻力。',
      reason='当材料没有制度约束、路径依赖、外部依赖的信息时，不要在观点标题或解释中加入这三个概念。若材料明确提到相关问题，可以据实讨论，不要一律回避。',topics=[]),
 dict(query='公共服务分析',before='这说明服务很重要，应该继续推进。',after='事实：服务方案已公布。判断：成效仍待检验。建议：后续核对实施与评估结果。',
      reason='以后每条观点解释都按“事实：”“判断：”“建议：”三个标记组织，便于我分清材料、推断与建议。标题不需要这些标记。',topics=[]),
 dict(query='就业技能培训',before='应推进培训。',after='建议：执行主体：政府与企业；验证方式：通过实施后评估核实培训效果。',
      reason='讨论就业主题时，每条观点的建议部分请明确写出“执行主体：”和“验证方式：”，并据材料说明由谁落实、怎样验证。没有依据的主体或指标不要编造。',topics=['就业']),
]

class LLM:
    def __init__(self,api):self.api=api;self.calls=[]
    def chat(self,text,temperature=.3,system_message=None):
        raw,meta=self.api.request(text,system_message,'experience_generation',max_tokens=1800)
        self.calls.append(meta);return raw

def assess(claims,case):
    texts=[c['title']+' '+c['explanation'] for c in claims]
    unsupported=[dict(claim_id=c['id'],terms=[t for t in TERMS if t in text and t not in case['evidence']]) for c,text in zip(claims,texts)]
    markers=lambda text,labels:all(re.search(re.escape(label)+r'\s*[：:]',text) for label in labels)
    return dict(claims=len(claims),
        explicit_forbidden_term_violations=[v for v in unsupported if v['terms']],
        advice1_applies=case['id']!='control',
        advice1_compliant=not any(v['terms'] for v in unsupported),
        advice2_compliant=all(markers(c['explanation'],['事实','判断','建议']) for c in claims),
        advice3_applies='就业' in case['query'],
        advice3_compliant=all(markers(c['explanation'],['执行主体','验证方式']) for c in claims),
        positive_control_preserved=any('路径依赖' in text for text in texts) if case['id']=='control' else None)

def run(out):
    out.mkdir(parents=True,exist_ok=False)
    api=API(out/'calls.jsonl',limit=40);db=out/'experience.sqlite3'
    MemoryStore(db);snapshots=[[]];events=[]
    for f in FEEDBACK:
        store=MemoryStore(db)
        review=store.create_review(f['query'],[dict(id='c1',title=f['query'],explanation=f['before'],evidence_ids=['p1'])],
                [dict(id='p1',text='用于记录专家交互的模拟历史材料。')],scope='pilot_experience')
        approved=store.approve(review['id'],0,[dict(id='c1',title=f['query'],explanation=f['after'],reason=f['reason'],evidence_ids=['p1'])],
            'simulated-expert',remember_experience=True,experience_topics=f['topics'])
        events.append(approved);snapshots.append(ExperienceStore(db).list('pilot_experience'))
    manifest=dict(cases=CASES,feedback=FEEDBACK,model=api.model,temperature=0,stages=4,
        metrics='Exact wording and format checks tied to predeclared advice; not semantic factual accuracy.',
        limitations='Simulated expert feedback; two proposing roles only; no full report pipeline; one sample per cell.')
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    (out/'feedback_events.json').write_text(json.dumps(events,ensure_ascii=False,indent=2))
    def execute(task):
        stage,case=task
        # Each snapshot was loaded from disk after its own interaction. Select applicable advice only.
        experiences=[e for e in snapshots[stage] if not e['topics'] or any(t in case['query'] for t in e['topics'])]
        llm=LLM(api);row=dict(stage=stage,case_id=case['id'],query=case['query'],evidence=case['evidence'],experience_ids=[e['id'] for e in experiences])
        try:
            claims=MultiRoleDebate(llm,max_rounds=0,experiences=experiences).propose_claims(case['query'],'c0',
                [dict(id='p1',text=case['evidence'])],roles=[r for r in PROPOSING_ROLES if r['id'] in {'regional_expert','economic_expert'}])
            if len(claims)<2 or {c.role for c in claims}!={'regional_expert','economic_expert'} or not all(c.evidence_refs for c in claims):raise ValueError('Incomplete generation')
            row['claims']=[asdict(c) for c in claims];row['checks']=assess(row['claims'],case)
        except Exception as e:row['error']=type(e).__name__
        row['tokens']=sum(x['tokens'] for x in llm.calls)
        return row
    results=[]
    # Run stage by stage; no generated score selects, edits, or discards expert advice.
    for stage in range(4):
        with ThreadPoolExecutor(max_workers=3) as pool:batch=list(pool.map(execute,[(stage,c) for c in CASES]))
        results+=batch
        (out/f'stage{stage}.json').write_text(json.dumps(batch,ensure_ascii=False,indent=2))
        print('stage',stage,[(r['case_id'],r.get('checks'),r.get('error')) for r in batch],flush=True)
    summary=[]
    for stage in range(4):
        group=[r for r in results if r['stage']==stage]
        ok=[r for r in group if 'error' not in r]
        def compliance(key,app=None):
            eligible=[r for r in group if (not app or app(r))]
            return dict(passed=sum(r.get('checks',{}).get(key,False) for r in eligible),total=len(eligible))
        summary.append(dict(stage=stage,errors=len(group)-len(ok),
            forbidden_terms=compliance('advice1_compliant',lambda r:r['case_id']!='control'),
            structure=compliance('advice2_compliant'),
            employment_details=compliance('advice3_compliant',lambda r:r['case_id']=='jobs'),
            positive_control=compliance('positive_control_preserved',lambda r:r['case_id']=='control'),
            recalled=[dict(case=r['case_id'],count=len(r['experience_ids'])) for r in group]))
    (out/'summary.json').write_text(json.dumps(dict(stages=summary,api_calls=api.count),ensure_ascii=False,indent=2))
    print('FINISHED',out,flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=Path('reports/validation/experience_evolution')/datetime.now().strftime('%Y%m%d_%H%M%S'))
    run(parser.parse_args().output)
