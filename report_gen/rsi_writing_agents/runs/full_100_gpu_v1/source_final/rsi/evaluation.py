"""Immutable external evaluator; never model-editable or shown to meta as code."""
from __future__ import annotations

import json
import random
import statistics
import sys

from .core import BENCH, digest, read_jsonl, save

sys.path.insert(0, str(BENCH))
# Reuse only the fixed prompt builder and local arithmetic, never its API client.
from run_gpt55_judge import DIMENSIONS, build_prompt, parse_and_recompute

JUDGE_MODEL = 'Qwen/Qwen2.5-72B-Instruct'


class ExternalEvaluator:
    def __init__(self, client, model=JUDGE_MODEL):
        self.client = client
        self.model = model
        self.template = (BENCH / 'judge_prompt.txt').read_text()
        self.prompt_hash = digest(self.template)

    def evaluate(self, public_row, reference, candidate):
        row = dict(public_row, reference_output=reference, candidate_output=candidate)
        raw = self.client.call('external_judge', self.model, build_prompt(self.template, row), max_tokens=4096)
        return {'judgment': parse_and_recompute(raw, candidate['article']),
                'judge_model': self.model, 'prompt_hash': self.prompt_hash}


def summarize(rows):
    scores = [r['judgment']['final_total'] for r in rows]
    dims = {d: statistics.mean(r['judgment']['dimensions'][d]['score'] for r in rows) for d in DIMENSIONS}
    return {'count': len(rows), 'mean': statistics.mean(scores), 'min': min(scores), 'max': max(scores),
            'dimensions': dims,
            'diagnostics': {d: {'flagged': sum(bool(r['judgment'].get('diagnostics', {}).get(d)) for r in rows),
                                'mentions': sum(len(r['judgment'].get('diagnostics', {}).get(d, [])) for r in rows)}
                            for d in ('unsupported_claims', 'omitted_points', 'style_breaks', 'hard_cliches')}}


def paired(a, b):
    """a minus b; IDs must match, no dropping failed/low-scoring samples."""
    aa = {r['benchmark_id']: r['judgment']['final_total'] for r in a}
    bb = {r['benchmark_id']: r['judgment']['final_total'] for r in b}
    if aa.keys() != bb.keys() or len(aa) != len(a) or len(bb) != len(b):
        raise ValueError('Paired evaluation requires unique identical IDs')
    diffs = [aa[k] - bb[k] for k in sorted(aa)]
    rng = random.Random(20261017)
    means = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(10000))
    return {'n': len(diffs), 'delta': statistics.mean(diffs),
            'bootstrap_95': [means[250], means[9749]],
            'wins': sum(x > 0 for x in diffs), 'ties': sum(x == 0 for x in diffs),
            'losses': sum(x < 0 for x in diffs),
            'scope': 'item resampling only; excludes judge/generation variability'}


def create_split(path):
    # Independent of scores and generated text; round-robin over shuffled themes.
    rows = read_jsonl(BENCH / 'pengpai_shelun_benchmark_100.jsonl')
    rng = random.Random(20261017)
    groups = {}
    for r in rows:
        groups.setdefault(r['metadata'].get('theme', 'unknown'), []).append(r['benchmark_id'])
    for values in groups.values():
        rng.shuffle(values)
    themes = sorted(groups)
    rng.shuffle(themes)
    order = []
    while any(groups.values()):
        for theme in themes:
            if groups[theme]:
                order.append(groups[theme].pop())
    obj = {'seed': 20261017, 'data_sha256': digest((BENCH / 'pengpai_shelun_benchmark_100.jsonl').read_bytes()),
           'dev': order[:6], 'validation': order[6:12], 'holdout': order[12:22], 'reserve': order[22:],
           'warning': 'Internal holdout from a historically reused benchmark; not a new untouched test set.'}
    if path.exists():
        if json.loads(path.read_text()) != obj:
            raise ValueError('Frozen split mismatch')
    else:
        save(path, obj)
    return obj
