import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from experiments.expert_memory.core import MemoryStore
from experiments.expert_memory.demo import create_app, seed
from modules.expert_experience import ExperienceStore, ExperienceAwareLLM
from modules.agentic_report.debate import MultiRoleDebate

class ExperienceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'db.sqlite3';self.reviews=MemoryStore(self.path);self.mem=ExperienceStore(self.path)
    def add(self,advice='避免无依据推断',topics=None,remember=True):
        r=seed(self.reviews);edits=[dict(c,reason='') for c in r['claims']]
        result=self.reviews.approve(r['id'],0,edits,'expert',remember_experience=remember,feedback=advice,experience_topics=topics)
        return result
    def test_feedback_only_is_saved_without_rewriting_rules(self):
        r=self.add();self.assertTrue(r['saved_experience_id']);self.assertEqual(self.mem.retrieve('任何主题','demo')[0]['advice'],['避免无依据推断'])
    def test_accumulation_and_restart(self):
        self.add('建议一');self.add('建议二')
        self.assertEqual([e['advice'][0] for e in ExperienceStore(self.path).retrieve('新主题','demo')],['建议一','建议二'])
    def test_changed_example_and_reason_saved(self):
        r=seed(self.reviews);edits=[dict(c,reason='核验后保留') for c in r['claims']]
        edits[0].update(explanation='证据只能支持相关关系',reason='不能由相关推出因果')
        self.reviews.approve(r['id'],0,edits,'expert',remember_experience=True)
        e=self.mem.retrieve('新任务','demo')[0];self.assertEqual(len(e['changes']),1)
        self.assertEqual(e['changes'][0]['before']['explanation'],r['claims'][0]['explanation'])
        self.assertEqual(e['changes'][0]['after']['explanation'],'证据只能支持相关关系')
    def test_deletion_requires_reason_and_rolls_back(self):
        r=seed(self.reviews);edits=[dict(r['claims'][0],reason='保留')]
        with self.assertRaises(ValueError):self.reviews.approve(r['id'],0,edits,'expert',remember_experience=True)
        self.assertEqual(self.mem.list('demo'),[])
        self.assertEqual(self.reviews.get_review(r['id'])['revision'],0)
        self.reviews.approve(r['id'],0,edits,'expert',remember_experience=True,feedback='尚未实施，不能声称已见效')
        self.assertEqual(self.mem.list('demo')[0]['changes'][0]['action'],'delete')
    def test_scope_topic_no_leak(self):
        self.add('明确执行主体',['就业'])
        self.assertEqual(len(self.mem.retrieve('就业培训','demo')),1)
        self.assertEqual(self.mem.retrieve('港口治理','demo'),[])
        self.assertEqual(self.mem.retrieve('就业培训','another-project'),[])
    def test_revoke_and_revise_are_explicit(self):
        old=self.add()['saved_experience_id']
        new=self.mem.revise(old,'demo','有因果证据时保留结论','expert')
        self.assertEqual(len(self.mem.retrieve('主题','demo')),1)
        self.assertEqual(self.mem.list('demo')[0]['status'],'superseded')
        self.mem.revoke(new['id'],'demo');self.assertEqual(self.mem.retrieve('主题','demo'),[])
    def test_no_change_creates_no_experience(self):
        self.add('');self.assertEqual(self.mem.list('demo'),[])
    def test_no_remember_keeps_memory_empty(self):
        r=seed(self.reviews)
        self.reviews.approve(r['id'],0,[dict(c,reason='保留') for c in r['claims']],'expert',feedback='仅本次',remember_experience=False)
        self.assertEqual(self.mem.list('demo'),[])
    def test_prompt_snapshot_and_no_memory_compatibility(self):
        llm=Mock();llm.chat.return_value='ok'
        ExperienceAwareLLM(llm,[]).chat('x',system_message='role');llm.chat.assert_called_once_with('x',temperature=.3,system_message='role')
        self.add();items=self.mem.retrieve('主题','demo');wrapper=ExperienceAwareLLM(llm,items)
        items[0]['advice'][0]='后来改动';wrapper.chat('evidence',system_message='role')
        self.assertIn('避免无依据推断',llm.chat.call_args.kwargs['system_message'])
        self.assertNotIn('后来改动',llm.chat.call_args.kwargs['system_message'])
    def test_debate_all_calls_use_same_experience(self):
        self.add();llm=Mock();llm.chat.return_value='{"challenges": []}'
        debate=MultiRoleDebate(llm,max_rounds=1,experiences=self.mem.retrieve('主题','demo'))
        from modules.agentic_report.models import Claim
        c=Claim('c1','c0','regional_expert','标题','解释')
        debate._challenge('主题',[c],[],1)
        llm.chat.return_value='{"revisions": []}';debate._revise('主题',[c],['具体质询'],1)
        self.assertEqual(llm.chat.call_count,3)
        self.assertTrue(all('避免无依据推断' in x.kwargs['system_message'] for x in llm.chat.call_args_list))
    def test_http_generate_automatically_recalls_and_records(self):
        self.add('明确事实来源');app=create_app(self.path);fake=Mock()
        fake.chat.return_value=json.dumps({'claims':[dict(title='分析',explanation='基于材料分析',evidence_ids=['p1'],stance='cautious',confidence=.8)]})
        app.config['EXPERIENCE_LLM_FACTORY']=lambda:fake
        r=app.test_client().post('/api/arguments/generate',json={'query':'新主题','evidence':'材料原文'})
        self.assertEqual(r.status_code,200)
        self.assertEqual(len(r.json['used_experience_ids']),1)
        self.assertEqual(len(r.json['claims']),2)
        self.assertIn('明确事实来源',fake.chat.call_args.kwargs['system_message'])

if __name__=='__main__':unittest.main()
