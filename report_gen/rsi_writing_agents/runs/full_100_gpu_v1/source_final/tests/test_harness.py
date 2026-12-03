import copy
import json
import unittest
import tempfile
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

from rsi.api import APIHTTPError, Client, committed_tokens, connection
from rsi.core import ROOT
from rsi.evaluation import paired
from rsi.meta import MetaAgent
from rsi.task import WritingTaskAgent, apply_patches, sentences, validate_config


class HarnessTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / 'configs/fixed_repair.json').read_text())
        self.article = '第一句测试事实。\n\n' + '这是有依据的分析判断。' * 45
        self.draft = {'topic': '测试', 'sections': [{'id': 1, 'draft': '第一句事实。', 'function': '事件引入'}]}
        first = sentences(self.article)[0]
        self.edit = {'sentence_id': 0, 'sha256': first['sha256'], 'replacement': '第一句事实。',
                     'kind': 'contradiction', 'source_section_ids': [1]}

    def test_sentence_roundtrip(self):
        for text in [self.article, '句子。”\n下一段。\n', '无标点文字', '']:
            self.assertEqual(''.join(s['text'] for s in sentences(text)), text)

    def test_invalid_audit_preserves_article_and_flags_review(self):
        class FakeClient:
            def object(self, role, model, prompt, **kwargs):
                raise json.JSONDecodeError('Invalid audit', 'bad', 0)
        initial = {'title': '标题', 'article': self.article, 'raw_output': self.article}
        result = WritingTaskAgent(FakeClient(), self.config).run(self.draft, initial)
        self.assertEqual(result['candidate_output']['article'], self.article)
        self.assertEqual(result['trace'][0]['status'], 'audit_rejected')
        self.assertEqual(result['quality_status'], 'needs_review')

    def test_patch_is_hash_locked_and_atomic(self):
        result, ratio = apply_patches(self.article, [self.edit], self.draft, self.config['task'])
        self.assertTrue(result.startswith('第一句事实。\n\n'))
        bad = dict(self.edit, sha256='wrong')
        with self.assertRaises(ValueError):
            apply_patches(self.article, [self.edit, bad], self.draft, self.config['task'])
        self.assertTrue(self.article.startswith('第一句测试事实。'))

    def test_reject_new_number(self):
        with self.assertRaises(ValueError):
            apply_patches(self.article, [dict(self.edit, replacement='2029年发布。')], self.draft, self.config['task'])

    def test_no_evaluator_or_budget_mutation(self):
        bad = copy.deepcopy(self.config)
        bad['evaluation'] = {'judge': 'easy'}
        with self.assertRaises(ValueError):
            validate_config(bad)
        bad = copy.deepcopy(self.config)
        bad['task']['verify'] = False
        with self.assertRaises(ValueError):
            validate_config(bad)

    def test_network_host_allowlist(self):
        with patch.dict('os.environ', {'RSI_API_KEY': 'test', 'RSI_API_BASE': 'https://example.org/v1'}):
            with self.assertRaises(ValueError):
                connection()

    def test_no_partial_paired_results(self):
        with self.assertRaises(ValueError):
            paired([{'benchmark_id': 'a', 'judgment': {'final_total': 90}}], [])

    def test_token_reservations_refund_only_known_usage(self):
        events = [{'event': 'reserve', 'call_id': 1, 'fingerprint': 'a', 'reserved_tokens': 1000},
                  {'event': 'reserve', 'call_id': 2, 'fingerprint': 'b', 'reserved_tokens': 1000},
                  {'event': 'failure', 'call_id': 2},
                  {'event': 'complete', 'call_id': 1, 'fingerprint': 'a', 'usage': {'total_tokens': 200}}]
        self.assertEqual(committed_tokens(events), 1200)

    def test_evolved_meta_is_actually_used(self):
        child = copy.deepcopy(self.config)
        child['meta']['instruction'] = '下一代先检查补丁被拒绝的原因，再提出最小且可验证的修改。'

        class FakeClient:
            prompts = []
            def object(self, role, model, prompt, **kwargs):
                self.prompts.append(prompt)
                return {'config': copy.deepcopy(child), 'hypothesis': 'reduce rejected patches'}

        client = FakeClient()
        first = MetaAgent(client, self.config['meta']).propose(self.config, [], [], True)
        MetaAgent(client, first['config']['meta']).propose(first['config'], [], [], True)
        self.assertTrue(client.prompts[1].startswith(child['meta']['instruction']))
        fixed = MetaAgent(client, self.config['meta']).propose(self.config, [], [], False)
        self.assertEqual(fixed['config']['meta'], self.config['meta'])

    def test_failed_verification_reverts_whole_patch(self):
        edit = self.edit
        class FakeClient:
            def object(self, role, model, prompt, **kwargs):
                if role == 'audit_edit':
                    return {'issues': [], 'patches': [edit]}
                return {'accept': False, 'new_unsupported_claims': [], 'new_omissions': [], 'reason': 'regression'}
        initial = {'title': '标题', 'article': self.article, 'raw_output': self.article}
        result = WritingTaskAgent(FakeClient(), self.config).run(self.draft, initial)
        self.assertEqual(result['candidate_output']['article'], self.article)
        self.assertEqual(result['trace'][0]['status'], 'verification_rejected')

    def test_fixed_meta_omitted_field_is_inherited(self):
        task = self.config['task']
        class FakeClient:
            def object(self, *args, **kwargs):
                return {'config': {'task': copy.deepcopy(task)}, 'hypothesis': 'task-only change'}
        child = MetaAgent(FakeClient(), self.config['meta']).propose(self.config, [], [], False)
        self.assertEqual(child['config']['meta'], self.config['meta'])

    def test_rate_limit_circuit_stops_new_paid_attempts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch('rsi.api.ROOT', root), patch('rsi.api.connection', return_value=('https://api.siliconflow.cn/v1/chat/completions', 'test')), \
                 patch('rsi.api.requests.post', return_value=SimpleNamespace(status_code=429, headers={})) as post, \
                 patch('rsi.api.time.sleep'):
                client = Client(root / 'runs/test')
                with self.assertRaises(APIHTTPError):
                    client.call('test', 'test', 'first')
                with self.assertRaisesRegex(RuntimeError, 'circuit open'):
                    client.call('test', 'test', 'second')
                self.assertEqual(post.call_count, 2)

    def test_full_run_budget_is_separate_from_legacy_pilot(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            legacy = root / 'runs/old/api_ledger.jsonl'
            legacy.parent.mkdir(parents=True)
            legacy.write_text(''.join(json.dumps({'event': 'reserve', 'call_id': i,
                'fingerprint': str(i), 'reserved_tokens': 10})+'\n' for i in range(260)))
            full = root / 'runs/full'
            obj = {'choices': [{'message': {'content': '{}'}, 'finish_reason': 'stop'}],
                   'model': 'test', 'usage': {'total_tokens': 2}}
            response = SimpleNamespace(status_code=200, json=lambda: obj)
            with patch('rsi.api.ROOT', root), patch('rsi.api.connection', return_value=('https://api.siliconflow.cn/v1/chat/completions', 'test')), \
                 patch('rsi.api.requests.post', return_value=response) as post:
                client = Client(full / 'api', max_calls=600, max_tokens=3500000, budget_scope=full)
                self.assertEqual(client.call('test', 'test', 'prompt'), '{}')
                self.assertEqual(post.call_count, 1)

    def test_scoped_requests_are_paced_without_sleeping_in_tests(self):
        with tempfile.TemporaryDirectory() as temp:
            scope=Path(temp)/'full'
            now=[100.0]
            def advance(seconds):
                now[0]+=seconds
            obj={'choices':[{'message':{'content':'{}'},'finish_reason':'stop'}],
                 'model':'test','usage':{'total_tokens':2}}
            response=SimpleNamespace(status_code=200,json=lambda:obj)
            with patch('rsi.api.connection',return_value=('https://api.siliconflow.cn/v1/chat/completions','test')), \
                 patch('rsi.api.requests.post',return_value=response), \
                 patch('rsi.api.time.time',side_effect=lambda:now[0]), \
                 patch('rsi.api.time.sleep',side_effect=advance) as sleep:
                client=Client(scope/'api',max_calls=5,max_tokens=100000,budget_scope=scope,min_request_interval=10)
                client.call('test','test','one')
                client.call('test','test','two')
                sleep.assert_called_once_with(10)
                self.assertEqual(json.loads((scope/'request_clock.json').read_text())['last_started'],110)


if __name__ == '__main__':
    unittest.main()
