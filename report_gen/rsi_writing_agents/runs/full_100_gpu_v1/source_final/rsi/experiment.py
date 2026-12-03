"""Small development search followed by frozen validation/holdout evaluation."""
from __future__ import annotations

import argparse
import copy
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .api import Client
from .core import BENCH, ROOT, digest, read_jsonl, save
from .evaluation import ExternalEvaluator, create_split, paired, summarize
from .meta import MetaAgent
from .task import WritingTaskAgent, validate_config

LORA_FILE = BENCH / 'results/Qwen2.5-7B-Instruct-pengpai-lora-v2_generations.jsonl'
GPT_FILE = BENCH / 'results/gpt-5.5_generations.jsonl'


class Experiment:
    def __init__(self, directory, workers=3):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.splits = create_split(self.directory / 'split_manifest.json')
        self.data = {r['benchmark_id']: r for r in read_jsonl(BENCH / 'pengpai_shelun_benchmark_100.jsonl')}
        self.lora = {r['benchmark_id']: r for r in read_jsonl(LORA_FILE)}
        self.gpt = {r['benchmark_id']: r for r in read_jsonl(GPT_FILE)}
        for pool in (self.lora, self.gpt):
            if pool.keys() != self.data.keys():
                raise ValueError('Baseline ID set mismatch')
            for k, r in pool.items():
                if r['input'] != self.data[k]['input'] or r['instruction'] != self.data[k]['instruction']:
                    raise ValueError('Baseline model-visible input mismatch')
        self.client = Client(self.directory)
        self.evaluator = ExternalEvaluator(self.client)
        self.workers = workers
        self.initial = validate_config(json.loads((ROOT / 'configs/fixed_repair.json').read_text()))
        self.archive = []
        fingerprints = {str(p): digest(p.read_bytes()) for p in [LORA_FILE, GPT_FILE, BENCH / 'judge_prompt.txt']}
        fingerprints.update({str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in (ROOT / 'rsi').glob('*.py')})
        manifest = {'started_at': time.time(), 'source_fingerprints': fingerprints,
                    'writer_mode': 'historical frozen BF16 LoRA-v2 outputs; not fresh generation',
                    'internal_model': 'Qwen/Qwen2.5-72B-Instruct',
                    'judge_model': self.evaluator.model,
                    'api_host': 'api.siliconflow.cn', 'max_calls': self.client.max_calls,
                    'max_reserved_tokens': self.client.max_tokens, 'workers': workers,
                    'hyperagents_commit': '59a68f672dfb92c74aeb7e61535d776fb36e172d',
                    'limits': 'configuration-level meta evolution, not unrestricted code or weight evolution'}
        mf = self.directory / 'manifest.json'
        if not mf.exists():
            save(mf, manifest)
        else:
            old = json.loads(mf.read_text())
            if old['source_fingerprints'] != fingerprints:
                raise ValueError('Source changed; use a new run directory')

    def evaluate(self, name, split, config=None, pool=None):
        folder = self.directory / name / split
        folder.mkdir(parents=True, exist_ok=True)
        if config:
            save(self.directory / name / 'config.json', config)

        def one(bid):
            file = folder / (bid + '.json')
            if file.exists():
                return json.loads(file.read_text())
            row = self.data[bid]
            # This narrow object is the entire task-visible data boundary.
            public = {'benchmark_id': bid, 'instruction': row['instruction'], 'input': copy.deepcopy(row['input'])}
            if config:
                generation_path = folder / (bid + '.generation.json')
                if generation_path.exists():
                    generation = json.loads(generation_path.read_text())
                else:
                    generation = WritingTaskAgent(self.client, config).run(public['input'], self.lora[bid]['candidate_output'])
                    save(generation_path, generation)
                candidate = generation['candidate_output']
            else:
                generation = {'trace': [], 'quality_status': 'baseline_unmodified'}
                candidate = (pool or self.lora)[bid]['candidate_output']
            result = self.evaluator.evaluate(public, row['reference_output'], candidate)
            result.update({'benchmark_id': bid, 'candidate_output': candidate,
                           'trace': generation['trace'], 'quality_status': generation['quality_status']})
            save(file, result)
            print(f'{name}/{split}/{bid}: {result["judgment"]["final_total"]}', flush=True)
            return result

        results = []
        errors = []
        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            future_map = {executor.submit(one, bid): bid for bid in self.splits[split]}
            for f in as_completed(future_map):
                try:
                    results.append(f.result())
                except Exception as exc:
                    errors.append({'id': future_map[f], 'error_type': type(exc).__name__, 'error': str(exc)[:200]})
        if errors:
            save(folder / 'failures.json', errors)
            raise RuntimeError(f'{name}/{split}: {len(errors)} failures; no partial mean reported')
        results.sort(key=lambda r: r['benchmark_id'])
        summary = summarize(results)
        summary['patch_status_counts'] = {}
        for r in results:
            for trace in r['trace']:
                key = trace['status']
                summary['patch_status_counts'][key] = summary['patch_status_counts'].get(key, 0) + 1
        save(folder / 'summary.json', summary)
        print(f'SUMMARY {name}/{split}: {summary["mean"]:.2f}', flush=True)
        return results

    @staticmethod
    def feedback(rows):
        return [{'benchmark_id': r['benchmark_id'], 'score': r['judgment']['final_total'],
                 'dimensions': {d: v['score'] for d, v in r['judgment']['dimensions'].items()},
                 'diagnostics': r['judgment'].get('diagnostics'),
                 'trace_summary': [{'status': t['status'], 'reason': t.get('reason'),
                                    'audit_issues': t.get('audit', {}).get('issues', []),
                                    'verification': t.get('verification')} for t in r['trace']]}
                for r in rows]

    def search(self):
        baseline = self.evaluate('baseline_lora', 'dev')
        self.evaluate('historical_gpt_output', 'dev', pool=self.gpt)
        fixed_rows = self.evaluate('fixed_repair', 'dev', self.initial)
        self.archive = [{'id': 'fixed_repair', 'parent': None, 'config': self.initial,
                         'mean': summarize(fixed_rows)['mean'], 'hypothesis': 'initial fixed localized repair'}]
        all_rows = {'fixed_repair': fixed_rows}
        # Both branches start at the same task/meta and get two proposal attempts.
        # Both use the same archive parent selection rule; only meta inheritance differs.
        for mode in ('hyper', 'fixed_meta'):
            branch = [self.archive[0]]
            for generation in range(1, 3):
                # Two-step latest-parent chain ensures the changed meta policy is
                # actually invoked in step 2, even if its first task child loses.
                # Winners are still selected over the full branch archive.
                parent = branch[-1]
                name = f'{mode}_{generation}'
                proposal_file = self.directory / name / 'proposal.json'
                if proposal_file.exists():
                    proposal = json.loads(proposal_file.read_text())
                else:
                    policy = parent['config']['meta'] if mode == 'hyper' else self.initial['meta']
                    proposal = MetaAgent(self.client, policy).propose(parent['config'], self.feedback(all_rows[parent['id']]),
                                [{'id': a['id'], 'mean': a['mean'], 'hypothesis': a['hypothesis']} for a in branch],
                                evolve_meta=(mode == 'hyper'))
                    save(proposal_file, proposal)
                child = proposal['config']
                child_rows = self.evaluate(name, 'dev', child)
                all_rows[name] = child_rows
                node = {'id': name, 'parent': parent['id'], 'config': child,
                        'mean': summarize(child_rows)['mean'], 'hypothesis': proposal['hypothesis'],
                        'proposer_meta_hash': proposal['proposer_meta_hash']}
                branch.append(node)
                self.archive.append(node)
                save(self.directory / 'archive.json', self.archive)
        # One winner per search arm (including the common initial fixed repair).
        winners = {mode: max([a for a in self.archive if a['id'].startswith(mode) or a['id'] == 'fixed_repair'],
                            key=lambda a: a['mean']) for mode in ('hyper', 'fixed_meta')}
        save(self.directory / 'dev_winners.json', winners)
        return winners

    def run(self):
        winners = self.search()
        validation = {}
        candidates = {a['id']: a for a in winners.values()}
        candidates['fixed_repair'] = self.archive[0]
        self.evaluate('baseline_lora', 'validation')
        self.evaluate('historical_gpt_output', 'validation', pool=self.gpt)
        for name, candidate in candidates.items():
            rows = self.evaluate(name, 'validation', candidate['config'])
            validation[name] = summarize(rows)['mean']
        selected_name = max(validation, key=validation.get)
        selected = candidates[selected_name]
        # Freeze BEFORE reading or evaluating holdout; never revise based on test.
        frozen_path = self.directory / 'frozen_candidate.json'
        if frozen_path.exists():
            frozen = json.loads(frozen_path.read_text())
            if frozen['id'] != selected_name or frozen['config'] != selected['config'] or frozen['validation'] != validation:
                raise ValueError('Frozen selection changed on resume')
        else:
            save(frozen_path, {**selected, 'validation': validation,
                   'freeze_time': time.time(), 'selection': 'validation mean, no holdout access'})
        base = self.evaluate('baseline_lora', 'holdout')
        gpt = self.evaluate('historical_gpt_output', 'holdout', pool=self.gpt)
        final = self.evaluate(selected_name, 'holdout', selected['config'])
        result = {'selected': selected_name, 'validation': validation,
                  'holdout': {selected_name: summarize(final), 'lora': summarize(base), 'gpt_output': summarize(gpt)},
                  'paired_vs_lora': paired(final, base), 'paired_vs_gpt_output': paired(final, gpt)}
        save(self.directory / 'result.json', result)
        return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', type=Path, default=ROOT / 'runs/pilot_v1')
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--stage', choices=['all', 'split', 'smoke'], default='all')
    args = p.parse_args()
    if args.stage == 'split':
        print(json.dumps(create_split(args.run_dir / 'split_manifest.json'), ensure_ascii=False, indent=2))
        return
    exp = Experiment(args.run_dir, args.workers)
    if args.stage == 'smoke':
        # Full dev baseline is a connectivity/schema calibration, not a selected subset.
        exp.evaluate('baseline_lora', 'dev')
    else:
        print(json.dumps(exp.run(), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
