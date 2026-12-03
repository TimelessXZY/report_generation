"""Frozen harness on 100 fresh GPU generations, with all-item paired scoring.

No evolution or candidate selection is performed. Original draft remains the
only model-visible source. Historical GPT articles are static scoring controls.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rsi.api import APIHTTPError, Client, committed_tokens
from rsi.core import BENCH, append, digest, read_jsonl, save
from rsi.evaluation import ExternalEvaluator, build_prompt, paired, summarize
from rsi.task import WritingTaskAgent, validate_config


class JSONClient(Client):
    """Retry malformed JSON without changing prompts; preserve every response."""
    def call(self, role, model, prompt, max_tokens=4096):
        from rsi.core import parse_json
        for attempt in range(2):
            raw = super().call(role, model, prompt, max_tokens)
            try:
                parse_json(raw)
                return raw
            except (ValueError, TypeError):
                fp = digest({'role': role, 'model': model, 'prompt': prompt,
                             'max_tokens': max_tokens, 'temperature': 0})
                cache = self.run_dir/'api_cache'/(fp+'.json')
                with self.lock:
                    if cache.exists():
                        rejected = cache.with_name(fp+f'.invalid.{time.time_ns()}.json')
                        cache.replace(rejected)
                    append(self.run_dir/'schema_rejections.jsonl', {'role': role,
                           'fingerprint': fp, 'time': time.time(), 'reason': 'Invalid JSON object'})
                if attempt:
                    raise


class FullBenchmark:
    def __init__(self, folder, workers=2):
        self.folder = Path(folder).resolve()
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lock_file = (self.folder/'.evaluator.lock').open('a')
        fcntl.flock(self.lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.rows = read_jsonl(BENCH/'pengpai_shelun_benchmark_100.jsonl')
        self.data = {r['benchmark_id']: r for r in self.rows}
        if len(self.rows) != 100 or len(self.data) != 100:
            raise ValueError('Expected exactly all 100 benchmark items')
        self.gpt = {r['benchmark_id']: r for r in read_jsonl(BENCH/'results/gpt-5.5_generations.jsonl')}
        if self.gpt.keys() != self.data.keys():
            raise ValueError('Static GPT control must contain the same 100 IDs')
        for bid, row in self.data.items():
            if self.gpt[bid]['input'] != row['input'] or self.gpt[bid]['instruction'] != row['instruction']:
                raise ValueError('Static GPT control input mismatch')
        frozen_path = ROOT/'runs/pilot_v2/frozen_candidate.json'
        self.frozen = json.loads(frozen_path.read_text())
        self.config = validate_config(copy.deepcopy(self.frozen['config']))
        self.client = JSONClient(self.folder/'api', max_calls=600, max_tokens=3500000,
                                 budget_scope=self.folder, min_request_interval=10)
        self.evaluator = ExternalEvaluator(self.client)
        self.workers = workers
        manifest = {'benchmark_sha256': digest((BENCH/'pengpai_shelun_benchmark_100.jsonl').read_bytes()),
                    'all_ids': list(self.data), 'frozen_harness_sha256': digest(frozen_path.read_bytes()),
                    'frozen_config': self.config, 'fresh_lora_generation_required': True,
                    'judge_model': self.evaluator.model, 'judge_prompt_sha256': self.evaluator.prompt_hash,
                    'internal_model': 'Qwen/Qwen2.5-72B-Instruct', 'evolution_enabled': False,
                    'static_gpt_sha256': digest((BENCH/'results/gpt-5.5_generations.jsonl').read_bytes()),
                    'api_host': 'api.siliconflow.cn', 'temperature': 0, 'enable_thinking': False,
                    'request_pacing_seconds': 10,
                    'budget': {'scope': str(self.folder), 'max_attempts': 600, 'max_committed_tokens': 3500000,
                      'reason': 'New user-requested full 100-item inference and evaluation; separate from completed pilot.'},
                    'score_use': 'All-100 descriptive evaluation of frozen strategy; development items included.',
                    'cache_policy': 'Identical model/prompt/article evaluations shared within this run; no pilot cache imported.',
                    'source_hashes': {str(p.relative_to(ROOT)): digest(p.read_bytes())
                         for p in [*sorted((ROOT/'rsi').glob('*.py')), Path(__file__).resolve(),
                                   ROOT/'scripts/full_local_writer.py']}}
        mf = self.folder/'evaluation_manifest.json'
        if mf.exists():
            previous = json.loads(mf.read_text())
            previous.pop('infrastructure_amendments', None)
            if previous != manifest:
                raise ValueError('Frozen full evaluation protocol changed; refuse mixed results')
        else:
            save(mf, manifest)
        save(self.folder/'frozen_harness.json', self.frozen)
        self.errors = read_jsonl(self.folder/'case_errors.jsonl')
        self.attempts = Counter((e['kind'], e['benchmark_id']) for e in self.errors
                               if '429' not in e['error'] and 'circuit open' not in e['error'])

    def path(self, bid, name):
        return self.folder/'items'/bid/(name+'.json')

    def judge(self, bid, candidate, generator):
        row = self.data[bid]
        public = {'instruction': row['instruction'], 'input': row['input']}
        result = self.evaluator.evaluate(public, row['reference_output'], candidate)
        prompt = build_prompt(self.evaluator.template, dict(public, reference_output=row['reference_output'], candidate_output=candidate))
        fp = digest({'role': 'external_judge', 'model': self.evaluator.model, 'prompt': prompt,
                     'max_tokens': 4096, 'temperature': 0})
        event = json.loads((self.client.run_dir/'api_cache'/(fp+'.json')).read_text())['event']
        result.update({'benchmark_id': bid, 'generator_model': generator,
              'candidate_output': candidate, 'input_sha256': digest(public),
              'judge_inference': {'latency_seconds': event['seconds'], 'total_latency_seconds': event['seconds'],
                'finish_reason': event['finish_reason'], 'usage': event['usage'], 'attempts': 1,
                'call_id': event['call_id'], 'request_fingerprint': fp,
                'note': 'Exact duplicate article requests reuse this same evaluation within the run.'}})
        return result

    def case(self, kind, bid):
        if kind == 'gpt':
            target = self.path(bid, 'gpt_judgment')
            if not target.exists():
                save(target, self.judge(bid, self.gpt[bid]['candidate_output'], 'gpt-5.5-static-historical-output'))
            print(f'COMPLETE gpt {bid}', flush=True)
            return
        row = self.data[bid]
        initial = json.loads((self.folder/'lora'/(bid+'.json')).read_text())
        if initial['input'] != row['input'] or initial['instruction'] != row['instruction']:
            raise ValueError('Fresh LoRA input mismatch')
        if initial['inference']['truncated']:
            raise ValueError('Fresh LoRA article truncated; never omit item or silently change token budget')
        baseline = self.path(bid, 'lora_judgment')
        if not baseline.exists():
            save(baseline, self.judge(bid, initial['candidate_output'], initial['model']))
        generation_path = self.path(bid, 'harness_generation')
        if not generation_path.exists():
            generation = WritingTaskAgent(self.client, self.config).run(row['input'], initial['candidate_output'])
            generation.update({'benchmark_id': bid, 'initial_article_sha256': digest(initial['candidate_output']),
                               'frozen_config_sha256': digest(self.config), 'input_sha256': digest(row['input'])})
            save(generation_path, generation)
        generation = json.loads(generation_path.read_text())
        if generation['initial_article_sha256'] != digest(initial['candidate_output']) or generation['frozen_config_sha256'] != digest(self.config):
            raise ValueError('Saved harness trajectory does not match fresh article/frozen config')
        target = self.path(bid, 'harness_judgment')
        if not target.exists():
            result = self.judge(bid, generation['candidate_output'], 'LoRA-v2-BF16-greedy-fresh+frozen-fixed-repair-v1')
            result['quality_status'] = generation['quality_status']
            save(target, result)
        print(f'COMPLETE harness {bid}', flush=True)

    def counts(self):
        return {'lora_generated': sum((self.folder/'lora'/(bid+'.json')).exists() for bid in self.data),
                'fresh_baseline_judged': sum(self.path(bid,'lora_judgment').exists() for bid in self.data),
                'harness_complete': sum(self.path(bid,'harness_judgment').exists() for bid in self.data),
                'gpt_control_judged': sum(self.path(bid,'gpt_judgment').exists() for bid in self.data)}

    def run(self):
        done = {('harness', bid) for bid in self.data if self.path(bid,'harness_judgment').exists()}
        done |= {('gpt', bid) for bid in self.data if self.path(bid,'gpt_judgment').exists()}
        pending = {}
        last_progress = 0
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            while len(done) < 200:
                inflight = set(pending.values())
                if self.client.rate_blocked and not pending:
                    print('RATE COOLDOWN 60 seconds; no queued request storm', flush=True)
                    time.sleep(60)
                    with self.client.lock:
                        self.client.rate_blocked = False
                        self.client.rate_failures = 0
                ready = [('harness', bid) for bid in self.data
                         if (self.folder/'lora'/(bid+'.json')).exists()]
                ready += [('gpt', bid) for bid in self.data]
                if not self.client.rate_blocked:
                    for key in ready:
                        if len(pending) >= self.workers:
                            break
                        if key in done or key in inflight:
                            continue
                        if self.attempts[key] >= 5:
                            raise RuntimeError(f'{key}: five failed attempts; stop without a partial score')
                        f = pool.submit(self.case, *key)
                        pending[f] = key
                        inflight.add(key)
                if pending:
                    finished, _ = wait(pending, timeout=3, return_when=FIRST_COMPLETED)
                    for future in finished:
                        key = pending.pop(future)
                        try:
                            future.result()
                            done.add(key)
                        except Exception as exc:
                            if '429' not in str(exc) and 'circuit open' not in str(exc):
                                self.attempts[key] += 1
                            append(self.folder/'case_errors.jsonl', {'kind': key[0], 'benchmark_id': key[1],
                                   'error_type': type(exc).__name__, 'error': str(exc)[:250], 'time': time.time()})
                            print(f'RETRY {key} {type(exc).__name__}: {str(exc)[:100]}', flush=True)
                            if 'Hard API budget' in str(exc):
                                raise
                            if not self.client.rate_blocked:
                                time.sleep(10)
                else:
                    if (self.folder/'writer_complete.json').exists() and self.counts()['lora_generated'] != 100:
                        raise RuntimeError('Writer stopped without all 100 fresh outputs')
                    time.sleep(3)
                if time.monotonic()-last_progress > 15:
                    events = read_jsonl(self.client.ledger)
                    progress = dict(self.counts(), api_attempts=sum(e['event']=='reserve' for e in events),
                           actual_tokens=sum(e.get('usage',{}).get('total_tokens',0) for e in events),
                           budget_commitment=committed_tokens(events), updated_at=time.time())
                    save(self.folder/'evaluation_progress.json', progress)
                    print('PROGRESS '+json.dumps(progress), flush=True)
                    last_progress = time.monotonic()
        self.finish()

    def finish(self):
        pools = {kind: [json.loads(self.path(bid, name).read_text()) for bid in self.data]
                 for kind, name in [('lora','lora_judgment'), ('harness','harness_judgment'), ('gpt','gpt_judgment')]}
        for rows in pools.values():
            if len(rows) != 100 or {r['benchmark_id'] for r in rows} != self.data.keys():
                raise ValueError('Full means require all 100 unique IDs')
        statuses = Counter()
        changed = 0
        for bid in self.data:
            generation = json.loads(self.path(bid,'harness_generation').read_text())
            statuses.update(t['status'] for t in generation['trace'])
            original = json.loads((self.folder/'lora'/(bid+'.json')).read_text())['candidate_output']
            changed += generation['candidate_output']['article'] != original['article']
        result = {'count': 100, 'fresh_lora': True, 'judge_model': self.evaluator.model,
                  'summaries': {k: summarize(v) for k,v in pools.items()},
                  'harness_vs_fresh_lora': paired(pools['harness'],pools['lora']),
                  'harness_vs_static_gpt': paired(pools['harness'],pools['gpt']),
                  'patch_status_counts': dict(statuses), 'articles_changed': changed,
                  'caveats': ['New judge scale; do not subtract historical 87.70/93.00.',
                    'Includes previous development topics; descriptive all-benchmark result, not untouched test.',
                    'Editor and primary judge use the same model; factual errors can escape verification.']}
        save(self.folder/'result.json', result)
        self.export(pools, result)
        self.report(result)
        print('FULL 100/100 COMPLETE '+json.dumps({k:v['mean'] for k,v in result['summaries'].items()}),flush=True)

    def export(self, pools, result):
        out = BENCH/'results'
        prefixes = {'lora':'Qwen2.5-7B-Instruct-pengpai-lora-v2-fresh-greedy-20261017',
                    'harness':'Qwen2.5-7B-Instruct-pengpai-lora-v2-harness-fixed-v1-fresh-greedy-20261017',
                    'gpt':'gpt-5.5-static-rejudged-qwen72-20261017'}
        exported = {}
        for kind, prefix in prefixes.items():
            generations, judgments = [], []
            scores = {r['benchmark_id']: r for r in pools[kind]}
            for bid, source in self.data.items():
                if kind == 'gpt':
                    generation = copy.deepcopy(self.gpt[bid])
                    generation['model'] = 'gpt-5.5-static-historical-output'
                else:
                    generation = copy.deepcopy(json.loads((self.folder/'lora'/(bid+'.json')).read_text()))
                    generation['model'] = 'Qwen2.5-7B-Instruct-pengpai-lora-v2-fresh-greedy'
                    if kind == 'harness':
                        repair = json.loads(self.path(bid,'harness_generation').read_text())
                        generation['candidate_output'] = repair['candidate_output']
                        generation['model'] = 'Qwen2.5-7B-Instruct-pengpai-lora-v2+harness-fixed-v1'
                        generation['harness'] = {'config_sha256':digest(self.config),
                            'trace_path':str(self.path(bid,'harness_generation')), 'quality_status':repair['quality_status']}
                    generation['reference_output'] = source['reference_output']
                    generation['metadata'] = source.get('metadata',{})
                    generation['model_path'] = '/home/admin2024/repos/models/Qwen2.5-7B-Instruct'
                    generation['adapter_path'] = '/home/admin2024/repos/models/Qwen2.5-7B-Instruct-pengpai-lora-v2'
                    inference = generation['inference']
                    inference['latency_seconds'] = inference['batch_seconds']
                    inference['usage'] = {'prompt_tokens':inference['prompt_tokens'],
                         'completion_tokens':inference['completion_tokens'],
                         'total_tokens':inference['prompt_tokens']+inference['completion_tokens']}
                    inference['generation_config'] = {'do_sample':False,'max_new_tokens':2048,'seed':42,
                                                     'dtype':'bfloat16','device':'cuda:0'}
                    inference['finish_reason'] = 'length' if inference['truncated'] else 'stop'
                    inference['generated_at'] = datetime.fromtimestamp(inference['generated_at'],timezone.utc).isoformat()
                generations.append(generation)
                r=scores[bid]
                judgments.append({'benchmark_id':bid,'generator_model':generation['model'],
                    'judge_model':r['judge_model'],'judgment':r['judgment'],
                    'judge_inference':r['judge_inference'],'metadata':source.get('metadata',{})})
            for suffix, rows in [('generations',generations),('judgments',judgments)]:
                target = out/(prefix+'_'+suffix+'.jsonl')
                content = ''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in rows)
                if target.exists() and target.read_text()!=content:
                    raise ValueError('Refuse to overwrite different existing benchmark result: '+str(target))
                temp=target.with_suffix(target.suffix+'.tmp');temp.write_text(content);temp.replace(target)
            from run_gpt55_judge import write_summary
            summary_path=out/(prefix+'_baseline_summary.json')
            summary=write_summary(summary_path,judgments,generations)
            summary.update({'run_dir':str(self.folder),
                 'protocol':'Fresh BF16 greedy GPU inference + frozen one-round harness; Qwen72B rejudge.',
                 'limitations':['Single judge pass per distinct article; identical article requests share the same evaluation.',
                   'Qwen72B is both editor/verifier and primary judge; self-preference and factual omissions remain possible.',
                   'All 100 benchmark topics include prior development topics; not an untouched test set.',
                   'Different judge from historical 87.70/93.00; no direct subtraction.']})
            save(summary_path,summary)
            exported[kind] = {'generations':str(out/(prefix+'_generations.jsonl')),
                            'judgments':str(out/(prefix+'_judgments.jsonl')),
                            'summary':str(out/(prefix+'_baseline_summary.json'))}
        save(self.folder/'export_manifest.json',exported)

    def report(self,result):
        events=read_jsonl(self.client.ledger)
        counts=Counter(e['event'] for e in events)
        cost={'counts':dict(counts),'known_actual_tokens':sum(e.get('usage',{}).get('total_tokens',0) for e in events),
              'committed_tokens':committed_tokens(events),'max_attempts':600,'max_tokens':3500000}
        save(self.folder/'api_cost_summary.json',cost)
        lines=['# 全100题：全新GPU LoRA推理与冻结harness评测','',
            '100题全部重新生成LoRA文章，未复用历史LoRA输出；使用BF16、GPU、贪心解码，harness及评分prompt冻结，不进行RSI搜索。','',
            '| 系统 | 题数 | 均分 |','|---|---:|---:|']
        for kind,title in [('lora','新LoRA原文'),('harness','新LoRA + 冻结harness'),('gpt','GPT静态历史输出，同裁判重新评分')]:
            lines.append(f'| {title} | 100 | {result["summaries"][kind]["mean"]:.2f} |')
        p=result['harness_vs_fresh_lora']
        lines+=['',f'相对同批新LoRA原文：{p["delta"]:+.2f}分；配对bootstrap 95%区间{p["bootstrap_95"]}；胜/平/负={p["wins"]}/{p["ties"]}/{p["losses"]}。',
            '',f'实际改文{result["articles_changed"]}/100；补丁状态：`{json.dumps(result["patch_status_counts"],ensure_ascii=False)}`。',
            '',f'裁判为{self.evaluator.model}；不同于历史GPT裁判，不能把本次均分直接减去历史87.70或93.00。包含之前开发题，因此这是冻结策略的全量描述性评测。',
            '',f'API请求尝试{counts["reserve"]}次，成功{counts["complete"]}次，失败{counts["failure"]}次；已知实际token {cost["known_actual_tokens"]:,}。只使用SiliconFlow，不请求历史内部网关。',
            '', '逐题生成/评分已按原benchmark结构导出至 `../benchmark/results/`，路径见本目录 `export_manifest.json`。完整核查、补丁、复核和回退轨迹在 `items/`。']
        (self.folder/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run-dir',type=Path,default=ROOT/'runs/full_100_gpu_v1')
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--finalize-only',action='store_true')
    args=p.parse_args()
    run=FullBenchmark(args.run_dir,args.workers)
    if args.finalize_only:
        run.finish()
    else:
        run.run()


if __name__=='__main__':
    main()
