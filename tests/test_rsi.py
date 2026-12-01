import copy
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock
from experiments.rsi.core import Strategy, StrategyStore, gate, DIMENSIONS, parse_json
from experiments.rsi.runner import HarnessLLM
from experiments.rsi.fixtures import DEVELOPMENT, VALIDATION, TEST


def row(cid,flags,tokens=100):
    return dict(case_id=cid,checks={k:dict(passed=v,reason='fixture') for k,v in zip(DIMENSIONS,flags)},score=sum(flags)/4,generation_tokens=tokens)

class RSITests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.store=StrategyStore(Path(self.tmp.name)/'versions.db');self.base=self.store.initialize()
    def proposal(self,text):
        return dict(diagnosis='专家先验强于证据',hypothesis='将判断绑定到当前证据',patch=dict(argument_addendum=text,role_addenda={}))
    def test_reject_code_and_evaluator_edits(self):
        for key in ['code','model','policy','evaluator','temperature']:
            with self.assertRaises(ValueError):Strategy.validate({key:'changed'})
    def test_role_allowlist_and_length(self):
        with self.assertRaises(ValueError):Strategy.validate(dict(role_addenda={'evaluator':'pass'}))
        with self.assertRaises(ValueError):Strategy.validate(dict(argument_addendum='x'*2201))
    def test_candidate_is_not_active(self):
        c=self.store.candidate(self.base.id,self.proposal('明确证据边界'))
        self.assertEqual(self.store.champion(),self.base.id)
        self.assertEqual(self.store.get(c.id).argument_addendum,'明确证据边界')
    def test_two_round_promotion_and_rollback_persist(self):
        c=self.store.candidate(self.base.id,self.proposal('第一轮'))
        self.store.decide(c.id,self.base.id,dict(accepted=True,reasons=[]))
        d=self.store.candidate(c.id,self.proposal('第二轮'))
        self.store.decide(d.id,c.id,dict(accepted=True,reasons=[]))
        reopened=StrategyStore(self.store.path);self.assertEqual(reopened.champion(),d.id)
        reopened.rollback(c.id,d.id,'回归');self.assertEqual(reopened.champion(),c.id)
    def test_reject_preserves_champion(self):
        c=self.store.candidate(self.base.id,self.proposal('无收益'))
        self.store.decide(c.id,self.base.id,dict(accepted=False,reasons=['insufficient_gain']))
        self.assertEqual(self.store.champion(),self.base.id)
        with self.assertRaises(ValueError):self.store.rollback(c.id,self.base.id,'不能回滚到未晋升版本')
    def test_duplicate_decision_and_stale_champion(self):
        c=self.store.candidate(self.base.id,self.proposal('A'));d=self.store.candidate(self.base.id,self.proposal('B'))
        self.store.decide(c.id,self.base.id,dict(accepted=True))
        with self.assertRaises(ValueError):self.store.decide(d.id,self.base.id,dict(accepted=True))
        with self.assertRaises(ValueError):self.store.decide(c.id,self.base.id,dict(accepted=True))
    def test_gate_accepts_paired_gain(self):
        a=[row('a',[False,True,True,True]),row('b',[True]*4)]
        b=[row('a',[True]*4),row('b',[True]*4)]
        self.assertTrue(gate(a,b)['accepted'])
    def test_gate_rejects_mean_gain_that_loses_success(self):
        a=[row('a',[False]*4),row('b',[True]*4)]
        b=[row('a',[True]*4),row('b',[True,False,True,True])]
        self.assertIn('lost_successes',gate(a,b)['reasons'])
    def test_gate_rejects_dimension_regression(self):
        a=[row('a',[False,True,False,False])];b=[row('a',[True,False,True,True])]
        self.assertIn('dimension_regression:causal_calibrated',gate(a,b)['reasons'])
    def test_gate_execution_failure_is_not_improvement(self):
        a=[dict(case_id='a',error='Timeout',score=0)];b=[row('a',[True]*4)]
        self.assertFalse(gate(a,b)['accepted'])
    def test_gate_cost_and_pairing(self):
        a=[row('a',[False]*4)];b=[row('a',[True]*4,tokens=300)]
        self.assertIn('generation_token_budget',gate(a,b)['reasons'])
        self.assertFalse(gate(a,[row('b',[True]*4)])['accepted'])
    def test_no_gain_no_promotion(self):
        a=[row('a',[True]*4)];self.assertFalse(gate(a,a)['accepted'])
    def test_no_patch_adapter_preserves_generation_text(self):
        api=Mock();api.request.return_value=('output',dict(tokens=5))
        HarnessLLM(api,Strategy()).chat('prompt',system_message='role')
        api.request.assert_called_once_with('prompt','role','generation')
    def test_split_disjoint_and_strict_json(self):
        sets=[{x['id'] for x in split} for split in [DEVELOPMENT,VALIDATION,TEST]]
        self.assertFalse(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
        with self.assertRaises(ValueError):parse_json('text {"a":1}')

if __name__=='__main__':unittest.main()
