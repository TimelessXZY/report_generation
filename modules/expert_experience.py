"""Expert-approved interaction experience, accumulated across argument tasks.
No self-authored policy patches, model training, or score-based promotion.
"""
import copy
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = '''CREATE TABLE IF NOT EXISTS expert_experiences
(id TEXT PRIMARY KEY, scope TEXT NOT NULL, status TEXT NOT NULL, payload TEXT NOT NULL);'''


def timestamp(): return datetime.now(timezone.utc).isoformat()


def build_experience(before, edits, reviewer, feedback='', topics=None, event_id=None):
    if not isinstance(feedback,str) or len(feedback)>3000:raise ValueError('交互建议限 3000 字')
    topics=topics or []
    if not isinstance(topics,list) or not all(isinstance(t,str) and t.strip() and len(t)<=100 for t in topics):
        raise ValueError('适用主题必须为关键词列表')
    original={c['id']:c for c in before['claims']}
    current={c['id']:c for c in edits}
    deleted=[cid for cid in original if cid not in current]
    if deleted and not feedback.strip():raise ValueError('请在交互建议中说明删除观点的原因')
    advice=[feedback.strip()] if feedback.strip() else []
    changes=[]
    for c in edits:
        old=original.get(c['id'])
        changed=old is None or any(old.get(k)!=c.get(k) for k in ['title','explanation','evidence_ids'])
        if changed:
            reason=c.get('reason','').strip()
            if not reason:raise ValueError('修改或新增观点需要填写原因')
            advice.append(reason)
            changes.append(dict(action='add' if old is None else 'edit',claim_id=c['id'],
                                before=copy.deepcopy(old),after=copy.deepcopy(c),reason=reason))
    for cid in deleted:
        changes.append(dict(action='delete',claim_id=cid,before=copy.deepcopy(original[cid]),after=None,reason=feedback.strip()))
    if not advice:return None
    advice=list(dict.fromkeys(advice))
    return dict(id=uuid.uuid4().hex,scope=before['scope'],stage='argument',status='active',
                review_id=before['id'],event_id=event_id,query=before['query'],reviewer=reviewer,
                advice=advice,changes=changes,topics=list(dict.fromkeys(t.strip() for t in topics)),
                evidence=copy.deepcopy(before['evidence']),created_at=timestamp())


class ExperienceStore:
    def __init__(self,path):
        self.path=str(path);Path(path).parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as db:db.execute(SCHEMA)
    def connect(self):return sqlite3.connect(self.path,timeout=10)
    @staticmethod
    def insert(db,item):
        db.execute('INSERT INTO expert_experiences VALUES(?,?,?,?)',
                   (item['id'],item['scope'],item['status'],json.dumps(item,ensure_ascii=False)))
    def list(self,scope):
        with self.connect() as db:
            rows=db.execute('SELECT payload FROM expert_experiences WHERE scope=? ORDER BY rowid',(scope,)).fetchall()
        return [json.loads(r[0]) for r in rows]
    def revoke(self,eid,scope):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row=db.execute('SELECT payload FROM expert_experiences WHERE id=? AND scope=?',(eid,scope)).fetchone()
            if not row:raise KeyError(eid)
            item=json.loads(row[0]);item.update(status='revoked',revoked_at=timestamp())
            db.execute('UPDATE expert_experiences SET status=?,payload=? WHERE id=?',('revoked',json.dumps(item,ensure_ascii=False),eid))
    def revise(self,eid,scope,advice,reviewer,topics=None):
        if not isinstance(advice,str) or not advice.strip() or len(advice)>3000:raise ValueError('请填写新的建议，限 3000 字')
        if not isinstance(reviewer,str) or not reviewer.strip():raise ValueError('需要审核人')
        if topics is not None and (not isinstance(topics,list) or not all(isinstance(t,str) and t.strip() for t in topics)):
            raise ValueError('主题格式错误')
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row=db.execute('SELECT payload FROM expert_experiences WHERE id=? AND scope=?',(eid,scope)).fetchone()
            if not row:raise KeyError(eid)
            old=json.loads(row[0])
            if old['status']!='active':raise ValueError('只能修订仍生效的经验')
            new=copy.deepcopy(old);new.update(id=uuid.uuid4().hex,advice=[advice.strip()],reviewer=reviewer,
                parent_id=eid,created_at=timestamp(),topics=topics if topics is not None else old['topics'])
            # Old examples are retained in storage for traceability, not re-injected after advice changes.
            new['changes']=[]
            old['status']='superseded'
            db.execute('UPDATE expert_experiences SET status=?,payload=? WHERE id=?',('superseded',json.dumps(old,ensure_ascii=False),eid))
            self.insert(db,new)
        return new
    def retrieve(self,query,scope,limit=8,budget=5000):
        if limit<1 or budget<1:return []
        selected=[];used=0;seen=set()
        for e in reversed(self.list(scope)):
            if e['status']!='active' or e['stage']!='argument':continue
            if e['topics'] and not any(t.casefold() in query.casefold() for t in e['topics']):continue
            fingerprint=tuple(e['advice'])
            if fingerprint in seen:continue
            compact=prompt_record(e);cost=len(json.dumps(compact,ensure_ascii=False))
            if used+cost>budget:continue
            selected.append(e);seen.add(fingerprint);used+=cost
            if len(selected)>=limit:break
        return list(reversed(selected))


def prompt_record(e):
    examples=[]
    for c in e.get('changes',[])[:2]:
        def text(v):return ((v or {}).get('title','')+' '+(v or {}).get('explanation','')).strip()[:220]
        examples.append(dict(action=c['action'],before=text(c.get('before')),after=text(c.get('after')),reason=c['reason']))
    return dict(experience_id=e['id'],expert_advice=e['advice'],historical_examples=examples)


class ExperienceAwareLLM:
    def __init__(self,llm,experiences):
        self.llm=llm;self.experiences=copy.deepcopy(experiences);self.calls=[]
    def chat(self,text,temperature=0.3,system_message=None):
        if not self.experiences:return self.llm.chat(text,temperature=temperature,system_message=system_message)
        memory=json.dumps([prompt_record(e) for e in self.experiences],ensure_ascii=False)
        system=(system_message or '')+'\n\n【专家已确认的历史交互经验】\n'+memory+'''\n遵循这些专家建议，避免重复曾被纠正的问题。当前证据和当前任务明确要求优先；历史建议高于角色的世界观偏好。历史案例仅解释如何修改，不是当前事实来源，不得照搬旧主题、数字或结论。建议只在其条件适用时执行，不能机械否定有充分证据的结论。不改变当前要求的 JSON 字段。'''
        self.calls.append(dict(experience_ids=[e['id'] for e in self.experiences]))
        return self.llm.chat(text,temperature=temperature,system_message=system)
