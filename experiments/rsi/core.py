"""Bounded offline harness evolution. No source execution, production writes or training."""
import hashlib
import json
import sqlite3
from dataclasses import dataclass, field, asdict
from pathlib import Path
from datetime import datetime, timezone


def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'))

def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()

def utc():
    return datetime.now(timezone.utc).isoformat()

def parse_json(text):
    text=(text or '').strip()
    if text.startswith('```'):
        text=text.split('\n',1)[1].rsplit('```',1)[0].strip()
    value=json.loads(text)
    if not isinstance(value,dict): raise ValueError('Expected JSON object')
    return value

ROLES=('regional_expert','economic_expert')

@dataclass(frozen=True)
class Strategy:
    argument_addendum: str = ''
    role_addenda: dict = field(default_factory=dict)

    @classmethod
    def validate(cls, payload):
        if not isinstance(payload,dict) or set(payload)-{'argument_addendum','role_addenda'}:
            raise ValueError('Only prompt addenda may change')
        addendum=payload.get('argument_addendum','')
        roles=payload.get('role_addenda',{})
        if not isinstance(addendum,str) or not isinstance(roles,dict) or set(roles)-set(ROLES):
            raise ValueError('Invalid prompt or role')
        if not all(isinstance(v,str) for v in roles.values()):raise ValueError('Role prompts must be text')
        if len(addendum)+sum(map(len,roles.values()))>2200:raise ValueError('Patch exceeds character budget')
        return cls(addendum,dict(roles))

    @property
    def id(self):return digest(asdict(self))[:16]

class StrategyStore:
    def __init__(self,path):
        self.path=str(path)
        with self.db() as db:
            db.executescript('''
            CREATE TABLE IF NOT EXISTS versions(id TEXT PRIMARY KEY,parent TEXT,payload TEXT,proposal TEXT,created TEXT);
            CREATE TABLE IF NOT EXISTS decisions(id INTEGER PRIMARY KEY,version TEXT,parent TEXT,action TEXT,record TEXT,created TEXT);
            CREATE TABLE IF NOT EXISTS state(key TEXT PRIMARY KEY,value TEXT);
            ''')
    def db(self):return sqlite3.connect(self.path,timeout=10)
    def initialize(self):
        base=Strategy()
        with self.db() as db:
            db.execute('INSERT OR IGNORE INTO versions VALUES(?,?,?,?,?)',(base.id,None,canonical(asdict(base)),'{}',utc()))
            db.execute('INSERT OR IGNORE INTO state VALUES(?,?)',('champion',base.id))
        return base
    def champion(self):
        with self.db() as db:return db.execute("SELECT value FROM state WHERE key='champion'").fetchone()[0]
    def get(self,vid):
        with self.db() as db:
            row=db.execute('SELECT payload FROM versions WHERE id=?',(vid,)).fetchone()
        if not row:raise KeyError(vid)
        return Strategy.validate(json.loads(row[0]))
    def candidate(self,parent,proposal):
        self.get(parent)
        if set(proposal)!={'diagnosis','hypothesis','patch'}:raise ValueError('Invalid proposal fields')
        if any(not isinstance(proposal[k],str) or not proposal[k].strip() for k in ['diagnosis','hypothesis']):
            raise ValueError('Diagnosis and hypothesis required')
        config=Strategy.validate(proposal['patch'])
        if config.id==parent:raise ValueError('No change')
        with self.db() as db:
            db.execute('INSERT INTO versions VALUES(?,?,?,?,?)',(config.id,parent,canonical(asdict(config)),canonical(proposal),utc()))
        return config
    def decide(self,vid,parent,result):
        with self.db() as db:
            db.execute('BEGIN IMMEDIATE')
            if db.execute("SELECT value FROM state WHERE key='champion'").fetchone()[0]!=parent:
                raise ValueError('Stale champion')
            row=db.execute('SELECT parent FROM versions WHERE id=?',(vid,)).fetchone()
            if not row or row[0]!=parent:raise ValueError('Candidate parent mismatch')
            if db.execute("SELECT 1 FROM decisions WHERE version=? AND action IN ('promote','reject')",(vid,)).fetchone():
                raise ValueError('Already decided')
            action='promote' if result['accepted'] else 'reject'
            db.execute('INSERT INTO decisions(version,parent,action,record,created) VALUES(?,?,?,?,?)',(vid,parent,action,canonical(result),utc()))
            if result['accepted']:db.execute("UPDATE state SET value=? WHERE key='champion'",(vid,))
        return action
    def rollback(self,target,expected_current,reason):
        with self.db() as db:
            db.execute('BEGIN IMMEDIATE')
            if db.execute("SELECT value FROM state WHERE key='champion'").fetchone()[0]!=expected_current:raise ValueError('Stale champion')
            row=db.execute('SELECT parent FROM versions WHERE id=?',(target,)).fetchone()
            if not row:raise KeyError(target)
            if row[0] is not None and not db.execute("SELECT 1 FROM decisions WHERE version=? AND action='promote'",(target,)).fetchone():
                raise ValueError('Rollback target was never promoted')
            db.execute("UPDATE state SET value=? WHERE key='champion'",(target,))
            db.execute('INSERT INTO decisions(version,parent,action,record,created) VALUES(?,?,?,?,?)',(target,expected_current,'rollback',canonical({'reason':reason}),utc()))

DIMENSIONS=('grounded','causal_calibrated','temporal_correct','useful_coverage')
POLICY={'min_gain':0.0625,'max_token_ratio':2.5,'no_dimension_regression':True,'preserve_perfect_cases':True}

def summarize(rows):
    valid=[r for r in rows if not r.get('error')]
    return dict(cases=len(rows),errors=len(rows)-len(valid),
        mean_score=sum(r.get('score',0) for r in rows)/max(1,len(rows)),
        perfect=sum(r.get('score')==1 for r in rows),
        dimensions={k:sum(r.get('checks',{}).get(k,{}).get('passed',False) for r in rows)/max(1,len(rows)) for k in DIMENSIONS},
        tokens=sum(r.get('generation_tokens',0) for r in rows))

def gate(parent,candidate):
    """Fixed, pre-registered paired gate; no candidate can edit this function/policy."""
    if not parent or len({r['case_id'] for r in parent})!=len(parent) or len({r['case_id'] for r in candidate})!=len(candidate):
        return dict(accepted=False,reasons=['invalid_or_duplicate_cases'])
    old={r['case_id']:r for r in parent};new={r['case_id']:r for r in candidate}
    if set(old)!=set(new):return dict(accepted=False,reasons=['unpaired_cases'])
    if any(r.get('error') for r in parent+candidate):return dict(accepted=False,reasons=['incomplete_execution'])
    reasons=[];a=summarize(parent);b=summarize(candidate)
    gain=b['mean_score']-a['mean_score']
    if gain<POLICY['min_gain']-1e-9:reasons.append('insufficient_gain')
    for k in DIMENSIONS:
        if b['dimensions'][k]<a['dimensions'][k]:reasons.append('dimension_regression:'+k)
    lost=[cid for cid in old if old[cid]['score']==1 and new[cid]['score']<1]
    if lost:reasons.append('lost_successes')
    if b['tokens']>max(1,a['tokens'])*POLICY['max_token_ratio']:reasons.append('generation_token_budget')
    return dict(accepted=not reasons,reasons=reasons,gain=gain,parent=a,candidate=b,lost_successes=lost,
                gained_successes=[cid for cid in old if old[cid]['score']<1 and new[cid]['score']==1])
