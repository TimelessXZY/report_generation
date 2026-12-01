"""Local-only interactive review prototype: python -m experiments.expert_memory.demo."""
import os
import threading
from pathlib import Path
from flask import Flask, jsonify, request, render_template, send_file
from .core import MemoryStore, Conflict
from modules.expert_experience import ExperienceStore


def seed(store):
    return store.create_review('人工智能与就业（模拟审核案例）',[
        {'id':'c1','title':'人工智能必然创造就业','explanation':'采用人工智能的企业招聘增加，说明人工智能必然带来就业增长。','evidence_ids':['p1']},
        {'id':'c2','title':'培训计划已提升就业能力','explanation':'培训计划已经改善劳动者就业能力。','evidence_ids':['p2']}
    ],[
        {'id':'p1','text':'一项观察性调查发现，采用人工智能工具的企业同期招聘需求增加。调查未排除行业景气等其他因素。'},
        {'id':'p2','text':'有关机构拟开展劳动者技能培训，项目尚未实施，未公布效果评估。'}
    ])


def create_app(db_path):
    app=Flask(__name__,template_folder='templates')
    app.config['MAX_CONTENT_LENGTH']=128*1024
    store=MemoryStore(db_path)
    app.config['STORE']=store
    experience_store=ExperienceStore(db_path)
    generation_lock=threading.Lock()

    @app.get('/')
    def index(): return render_template('review.html')

    @app.get('/design')
    def design(): return send_file(Path(__file__).resolve().parents[2]/'docs'/'expert_memory_design.html')

    @app.post('/api/demo')
    def new(): return jsonify(seed(store))

    @app.get('/api/review/<rid>')
    def get(rid): return jsonify(store.get_review(rid))

    @app.post('/api/review/<rid>/approve')
    def approve(rid):
        d=request.get_json()
        return jsonify(store.approve(rid,d['revision'],d['edits'],d['reviewer'],d.get('rules'),
            remember_experience=d.get('remember_experience',False),feedback=d.get('feedback',''),experience_topics=d.get('experience_topics')))

    @app.get('/api/experiences')
    def experiences(): return jsonify(experience_store.list('demo'))

    @app.get('/api/experiences/recall')
    def recall_experiences(): return jsonify(experience_store.retrieve(request.args.get('query',''),'demo'))

    @app.post('/api/experiences/<eid>/revoke')
    def revoke_experience(eid): experience_store.revoke(eid,'demo'); return jsonify(ok=True)

    @app.post('/api/experiences/<eid>/revise')
    def revise_experience(eid):
        d=request.get_json()
        return jsonify(experience_store.revise(eid,'demo',d['advice'],d['reviewer'],d.get('topics')))

    @app.post('/api/arguments/generate')
    def generate_arguments():
        d=request.get_json()
        if not isinstance(d,dict):raise ValueError('请求必须是 JSON 对象')
        query=d.get('query','');text=d.get('evidence','')
        if not isinstance(query,str) or not query.strip() or len(query)>500:raise ValueError('主题限 1–500 字')
        if not isinstance(text,str) or not text.strip() or len(text)>12000:raise ValueError('材料限 1–12000 字')
        if not generation_lock.acquire(blocking=False):return jsonify(error='已有观点生成任务，请稍后再试'),409
        try:
            from modules.agentic_report.debate import MultiRoleDebate
            from modules.agentic_report.roles import PROPOSING_ROLES
            from .experiment import LiveLLM
            factory=app.config.get('EXPERIENCE_LLM_FACTORY',LiveLLM)
            selected=experience_store.retrieve(query,'demo')
            evidence=[dict(id='p1',text=text.strip())]
            claims=MultiRoleDebate(factory(),max_rounds=0,experiences=selected).propose_claims(query,'c0',evidence,
                roles=[r for r in PROPOSING_ROLES if r['id'] in {'regional_expert','economic_expert'}])
            if not claims or not all(c.evidence_refs for c in claims):raise ValueError('生成观点或证据引用不完整，请重试')
            items=[dict(id=c.id,title=c.title,explanation=c.explanation,evidence_ids=[e.paragraph_id for e in c.evidence_refs]) for c in claims]
            return jsonify(store.create_review(query,items,evidence,used_experience_ids=[e['id'] for e in selected]))
        except ValueError:raise
        except Exception as exc:
            return jsonify(error='观点生成失败：'+type(exc).__name__),502
        finally:generation_lock.release()

    @app.get('/api/rules')
    def rules(): return jsonify(store.rules())

    @app.post('/api/rules/<rid>/revoke')
    def revoke(rid): store.revoke(rid); return jsonify(ok=True)

    @app.get('/api/recall')
    def recall(): return jsonify(store.retrieve(request.args.get('query','')))

    @app.errorhandler(ValueError)
    def invalid(e): return jsonify(error=str(e)),409 if isinstance(e,Conflict) else 400

    @app.errorhandler(KeyError)
    def missing(e): return jsonify(error='记录或必需字段不存在'),404

    return app


if __name__=='__main__':
    path=os.environ.get('RG_EXPERT_DEMO_DB',str(Path(__file__).parent/'demo.sqlite3'))
    create_app(path).run(host='127.0.0.1',port=int(os.environ.get('RG_EXPERT_DEMO_PORT','5013')),debug=False)
