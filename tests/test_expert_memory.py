import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from experiments.expert_memory.core import MemoryStore, Conflict, RuleAwareLLM, audit_claims
from experiments.expert_memory.demo import seed, create_app

class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'memory.db'; self.store=MemoryStore(self.path)
        self.review=seed(self.store)
        self.edits=[dict(id='c1',title='相关不是因果',explanation='观察性证据不足以识别因果。',reason='减少过度推断',evidence_ids=['p1'])]
        self.rule=dict(key='causality',instruction='不得把相关当因果。',topics=['人工智能'])
    def approve(self,rules=None):
        return self.store.approve(self.review['id'],0,self.edits,'expert',rules)
    def test_only_explicit_rules_are_remembered(self):
        self.approve(); self.assertEqual(self.store.rules(),[])
    def test_persistence_scope_and_topic(self):
        self.approve([self.rule]); new=MemoryStore(self.path)
        self.assertEqual(len(new.retrieve('人工智能就业')),1)
        self.assertEqual(new.retrieve('港口建设'),[])
        self.assertEqual(new.retrieve('人工智能',scope='another-project'),[])
        self.assertEqual(new.get_review(self.review['id'])['claims'],self.edits)
    def test_duplicate_and_stale_submission(self):
        self.approve([self.rule])
        with self.assertRaises(Conflict): self.approve([self.rule])
        self.assertEqual(len(self.store.rules()),1)
    def test_invalid_evidence_rolls_back(self):
        self.edits[0]['evidence_ids']=['invented']
        with self.assertRaises(ValueError):self.approve([self.rule])
        self.assertEqual(self.store.get_review(self.review['id'])['revision'],0)
        self.assertEqual(self.store.rules(),[])
    def test_bad_rule_rolls_back_edits_and_prior_rule(self):
        with self.assertRaises(ValueError):self.approve([self.rule,dict(key='',instruction='bad')])
        self.assertEqual(self.store.rules(),[])
        self.assertEqual(self.store.get_review(self.review['id'])['status'],'awaiting_review')
    def test_revoke(self):
        self.approve([self.rule]);self.store.revoke(self.store.rules()[0]['id'])
        self.assertEqual(self.store.retrieve('人工智能'),[])
    def test_supersede_and_audit(self):
        self.approve([self.rule]);self.review=seed(self.store)
        self.rule['instruction']='证据有因果识别设计时才作因果推断。';self.approve([self.rule])
        self.assertEqual(len(self.store.retrieve('人工智能')),1)
        self.assertEqual(self.store.rules()[0]['status'],'superseded')
        with self.store.connect() as db:self.assertEqual(db.execute('SELECT count(*) FROM events').fetchone()[0],2)
    def test_expiry(self):
        self.rule['expires_at']='2000-01-01T00:00:00+00:00'
        with self.assertRaises(ValueError):self.approve([self.rule])
    def test_generation_adapter_and_empty_compatibility(self):
        llm=Mock();llm.chat.return_value='ok'
        RuleAwareLLM(llm,[]).chat('evidence',system_message='role')
        llm.chat.assert_called_once_with('evidence',temperature=.3,system_message='role')
        self.approve([self.rule]);adapter=RuleAwareLLM(llm,self.store.retrieve('人工智能'))
        adapter.chat('evidence',system_message='role')
        self.assertIn(self.rule['instruction'],llm.chat.call_args.args[0]);self.assertEqual(len(adapter.calls),1)
    def test_audit_invalid_or_missing_cannot_pass(self):
        llm=Mock();llm.chat.return_value='{"checks": []}'
        self.assertEqual(audit_claims(llm,[{'id':'c1'}],[],[])['status'],'needs_expert_review')
        llm.chat.return_value='not JSON'
        self.assertEqual(audit_claims(llm,[{'id':'c1'}],[],[])['status'],'needs_expert_review')
    def test_audit_violation_blocks_without_overwriting(self):
        import json
        llm=Mock();llm.chat.return_value=json.dumps({'checks':[dict(claim_id='c1',passed=False,issues=['无因果证据'],suggested_explanation='只能确认相关')]})
        claims=[{'id':'c1','explanation':'必然因果'}]
        result=audit_claims(llm,claims,[],[])
        self.assertEqual(result['status'],'needs_expert_review')
        self.assertEqual(claims[0]['explanation'],'必然因果')
    def test_http_approval_and_conflict(self):
        client=create_app(self.path).test_client()
        r=client.post('/api/review/'+self.review['id']+'/approve',json=dict(revision=0,edits=self.edits,reviewer='expert',rules=[self.rule]))
        self.assertEqual(r.status_code,200)
        self.assertEqual(client.get('/api/recall?query=人工智能').json[0]['instruction'],self.rule['instruction'])
        self.assertEqual(client.post('/api/review/'+self.review['id']+'/approve',json=dict(revision=0,edits=self.edits,reviewer='expert')).status_code,409)

if __name__=='__main__':unittest.main()
