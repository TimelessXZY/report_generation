import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from modules.style_controller import build_user_prompt, validate_draft, LocalStyleController
from modules.editorial_draft import validate_prepared, prepare_draft, evidence_packet, audit_article
from modules.agentic_report.models import Claim, EvidenceRef, FactVerdict, GameResult
from modules.plan_write_agent import PlanWriteAgent
from modules.vector_search import search_vectors
from tweet_clustering_report_clean import generate_report
from webapp.app import app
from webapp.services.report_service import ReportJob, JobManager


def fixture():
    texts = ['10月19日，某项修订草案提请审议，要求保证学校体育课时不被占用。',
             '草案提出构建全民健身公共服务体系，并完善公共体育设施建设。',
             '部分学校存在体育课被其他课程占用的情况，需要明确处理方式。',
             '后续需完善公园和社区体育设施，并明确场馆的公共服务安排。']
    refs = [EvidenceRef(f'p{i}', f'a{i}', t) for i, t in enumerate(texts)]
    claim = Claim('c1', 'cluster_0', 'regional_expert', '改善体育公共服务', '体育公共服务需完善', refs)
    clusters = [{'id': 'cluster_0', 'summary': '体育公共服务需完善', 'tweets': [{'id': r.paragraph_id, 'text': r.text} for r in refs]}]
    game = GameResult([claim], [], [FactVerdict('c1', True, .8)], clusters, {'sections': [{'id': 's1'}]})
    prepared = {'topic': '体育公共服务', 'sections': [dict(id=i+1, function=f, draft=t, evidence_ids=[f'p{i}'], evidence_quotes=[t]) for i, (t, f) in enumerate(zip(texts, ['事件引入', '背景铺垫', '问题分析', '建议倡议']))]}
    return game, prepared


class DraftTests(unittest.TestCase):
    def test_exact_training_prompt(self):
        _, prepared = fixture()
        draft = validate_draft(prepared)
        self.assertEqual(set(draft['sections'][0]), {'id', 'function', 'draft'})
        prompt = build_user_prompt(draft)
        self.assertIn('【无风格结构化写作草稿】\n{', prompt)
        self.assertNotIn('evidence_ids', prompt)

    def test_reject_invalid_refs_quotes_numbers(self):
        game, prepared = fixture()
        sources = evidence_packet(game.final_clusters, game)['sources']
        for field, value in [('evidence_ids', ['unknown']), ('evidence_quotes', ['不存在的引文']), ('draft', '2029年虚构事实')]:
            bad = copy.deepcopy(prepared)
            bad['sections'][0][field] = value
            with self.assertRaises(ValueError):
                validate_prepared(bad, sources)

    def test_no_rejected_claims_as_material(self):
        game, _ = fixture()
        game.fact_verdicts[0].score = .1
        with self.assertRaises(RuntimeError):
            evidence_packet(game.final_clusters, game)

    def test_retry_then_extractive_fallback(self):
        game, _ = fixture()
        llm = MagicMock()
        llm.chat.return_value = 'invalid json'
        controller = MagicMock(max_input_tokens=2048)
        controller.input_tokens.return_value = 500
        result = prepare_draft('体育公共服务', llm, game.final_clusters, {}, controller, game)
        self.assertEqual(result['mode'], 'extractive_fallback')
        self.assertEqual(len(result['validation_errors']), 2)
        validate_draft(result['input'])
        for s, p in zip(result['input']['sections'], result['provenance']):
            self.assertIn(s['draft'], result['packet']['sources'][p['evidence_ids'][0]]['text'])

    def test_review_failure_is_visible(self):
        audit = audit_article(MagicMock(chat=lambda *args, **kwargs: None), {}, '出现2029年数据')
        self.assertEqual(audit['status'], 'unavailable')
        self.assertEqual(audit['unmatched_numbers'], ['2029'])


class PipelineTests(unittest.TestCase):
    def run_pipeline(self, fail=False):
        game, prepared = fixture()
        tool = MagicMock(paragraph_index='paras', article_index='articles')
        paragraphs = game.final_clusters[0]['tweets']
        tool.search_paragraphs.return_value = paragraphs
        tool.cluster_paragraphs.return_value = {'n_clusters': 1, 'n_noise': 0, 'clusters': {'cluster_0': paragraphs}, 'representative_samples': {'cluster_0': paragraphs}}
        llm = tool.llm
        llm.chat.side_effect = [json.dumps(prepared, ensure_ascii=False), '{"supported":true,"issues":[]}', '{"unsupported_claims":[],"omitted_points":[]}']
        controller = MagicMock(max_input_tokens=2048)
        controller.input_tokens.return_value = 500
        controller.generate.return_value = {'final_text': '# 体育公共服务\n\n正文', 'title': '体育公共服务', 'article': '正文', 'writer': 'LoRA-v2', 'input_tokens':500,'output_tokens':600,'latency_seconds':1}
        if fail:
            controller.generate.side_effect = RuntimeError('模拟 GPU 推理失败')
        stages, ready = [], []
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args_file = root/'arguments.md'
            args_file.write_text('观点与证据')
            with patch('tweet_clustering_report_clean.rewrite_query', return_value={'rewritten_queries':['主题']}), \
                 patch('tweet_clustering_report_clean.retrieve_top_articles', return_value=[]), \
                 patch('tweet_clustering_report_clean.build_review_artifacts_dir', return_value=root), \
                 patch('tweet_clustering_report_clean.run_agentic_report_game', return_value=game), \
                 patch('tweet_clustering_report_clean.save_articles_at_argument_phase', return_value={}), \
                 patch('tweet_clustering_report_clean.save_arguments_markdown_from_game_result', return_value=args_file), \
                 patch('tweet_clustering_report_clean.build_and_save_run_metrics', return_value=({}, {'json':root/'metrics.json','md':root/'metrics.md'})), \
                 patch('modules.editorial_draft.get_style_controller', return_value=controller), \
                 patch.object(PlanWriteAgent, '_write_sections', side_effect=AssertionError('不应调用旧分节写作')):
                result = generate_report(tool, '主题', output_path=str(root/'report.md'), progress=lambda s,m:stages.append(s), arguments_ready=ready.append, evaluate=False)
            self.assertEqual(ready, ['观点与证据'])
            self.assertTrue((root/'controller_input.json').exists())
            self.assertIn('draft', stages)
            self.assertIn('writing', stages)
            if not fail:
                self.assertTrue(result['success'])
                self.assertIn('audit', stages)
                self.assertEqual(result['report']['stats']['writer'], 'LoRA-v2')
                self.assertTrue((root/'report.md').exists())
            else:
                self.assertFalse(result['success'])
                self.assertIn('GPU', result['message'])
                self.assertFalse((root/'report.md').exists())
        return result

    def test_complete_shared_pipeline(self):
        self.run_pipeline()

    def test_writer_failure_not_fake_success(self):
        self.run_pipeline(fail=True)

    def test_explicit_api_uses_original_writer_for_editorial(self):
        agent = PlanWriteAgent(MagicMock(model='api-model'), MagicMock())
        with patch.object(agent, '_build_plan', return_value={}), patch.object(agent, '_write_sections', return_value=[]), patch.object(agent, '_merge_sections', return_value='API社论'), patch.object(agent, '_refine_and_evaluate', return_value=('API社论',{})), patch('modules.editorial_draft.write_editorial') as local:
            result = agent.generate('主题','shelun',[],writing_mode='api')
        self.assertEqual(result['final_text'],'API社论')
        self.assertEqual(result['writer'],'api:api-model')
        local.assert_not_called()

    def test_gongwen_uses_original_writer(self):
        agent = PlanWriteAgent(MagicMock(), MagicMock())
        with patch.object(agent, '_build_plan', return_value={}), patch.object(agent, '_write_sections', return_value=[]), patch.object(agent, '_merge_sections', return_value='公文正文'), patch.object(agent, '_refine_and_evaluate', return_value=('公文正文',{})), patch('modules.editorial_draft.write_editorial') as local:
            result = agent.generate('主题','gongwen',[])
        self.assertEqual(result['final_text'],'公文正文')
        local.assert_not_called()


class WebTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_pages_and_bad_parameters(self):
        for path in ['/', '/api/benchmark','/api/report/writer','/api/style/sources']:
            self.assertEqual(self.client.get(path).status_code,200)
        for payload in [[], {'query':[]}, {'query':'x','size':-1}, {'query':'x','eps':float('nan')}, {'query':'x','min_samples':99}, {'query':'x'*501}, {'query':'主题','writing_mode':[]}, {'query':'主题','writing_mode':'unknown'}, {'query':'主题','report_style':'gongwen','writing_mode':'lora'}]:
            with patch('webapp.services.report_service.job_manager.create') as create:
                self.assertEqual(self.client.post('/api/report/generate',json=payload).status_code,400)
                create.assert_not_called()

    def test_downloads_and_structured_draft(self):
        job = ReportJob('主题','shelun',20,.3,2)
        job.arguments_ready = True
        job.arguments_markdown = '# 观点\n\n事实依据'
        job.report_ready = True
        job.final_markdown = '# 社论\n\n正文'
        job.final_report = {'title':'社论', 'writing_meta':{'structured_draft':validate_draft(fixture()[1])}}
        with patch('webapp.services.report_service.job_manager.get', return_value=job):
            for suffix in ['arguments.docx','report.docx']:
                response = self.client.get(f'/api/report/{job.id}/{suffix}')
                self.assertEqual(response.status_code,200)
                self.assertTrue(response.data.startswith(b'PK'))
            self.assertIn('input',self.client.get(f'/api/report/{job.id}/draft.json').get_json())
            self.assertIsNotNone(job.to_dict()['structured_draft'])

    def test_api_choice_reaches_job_manager(self):
        fake = MagicMock(id='job-id')
        with patch('webapp.services.report_service.job_manager.create', return_value=fake) as create:
            response=self.client.post('/api/report/generate',json={'query':'主题','writing_mode':'api'})
            self.assertEqual(response.status_code,200)
            self.assertEqual(create.call_args.kwargs['writing_mode'],'api')
        job=ReportJob('主题','shelun',20,.3,2,writing_mode='api')
        self.assertNotIn('draft',[stage['key'] for stage in job.stages])

    def test_queue_full_is_503(self):
        with patch('webapp.services.report_service.job_manager.create', side_effect=RuntimeError('队列已满')):
            self.assertEqual(self.client.post('/api/report/generate',json={'query':'主题'}).status_code,503)


class FactJudgeTests(unittest.TestCase):
    def test_parallel_verdicts_preserve_order(self):
        from modules.agentic_report.fact_judge import FactJudge
        game, _ = fixture()
        claims = [copy.deepcopy(game.claims[0]) for _ in range(4)]
        for i, claim in enumerate(claims):
            claim.id = f'claim-{i}'
        events = []
        judge = FactJudge(MagicMock(), progress=events.append)
        with patch.object(judge, '_judge_one_claim', side_effect=lambda query,c,challenges:FactVerdict(c.id,True,.8,band='pass')) as score:
            verdicts = judge.judge_claims('主题',claims)
        self.assertEqual([v.claim_id for v in verdicts],[c.id for c in claims])
        self.assertEqual(score.call_count,4)
        self.assertEqual(len(events),4)


class VectorTests(unittest.TestCase):
    def test_ann_and_legacy_index(self):
        for indexed in [True,False]:
            client = MagicMock()
            client._rg_vector_index_cache = {}
            client.indices.get_mapping.return_value = {'test':{'mappings':{'properties':{'vector':{'index':indexed}}}}}
            search_vectors(client,'test','vector',[0.1],20,['text'])
            body = client.search.call_args.kwargs['body']
            self.assertEqual('knn' in body,indexed)
            self.assertEqual('query' in body,not indexed)


if __name__ == '__main__':
    unittest.main()
