"""Second-model evaluation of the frozen holdout, without another search step."""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rsi.api import Client
from rsi.core import BENCH, read_jsonl, save
from rsi.evaluation import ExternalEvaluator, paired, summarize


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', type=Path, default=ROOT / 'runs/pilot_v2')
    p.add_argument('--phase', choices=['baseline', 'controls', 'all'], default='all')
    args = p.parse_args()
    folder = args.run_dir
    frozen = json.loads((folder / 'frozen_candidate.json').read_text())
    selected = frozen['id']
    splits = json.loads((folder / 'split_manifest.json').read_text())
    data = {r['benchmark_id']: r for r in read_jsonl(BENCH / 'pengpai_shelun_benchmark_100.jsonl')}
    client = Client(folder)
    evaluator = ExternalEvaluator(client, 'deepseek-ai/DeepSeek-V3.2')

    def one(name, bid):
        target = folder / 'secondary_judge' / name / (bid + '.json')
        if target.exists():
            return name, json.loads(target.read_text())
        primary = json.loads((folder / name / 'holdout' / (bid + '.json')).read_text())
        row = data[bid]
        public = {'instruction': row['instruction'], 'input': row['input']}
        result = evaluator.evaluate(public, row['reference_output'], primary['candidate_output'])
        result['benchmark_id'] = bid
        save(target, result)
        print(name, bid, result['judgment']['final_total'], flush=True)
        return name, result

    names = {'baseline_lora', 'historical_gpt_output'}
    if args.phase == 'baseline':
        names = {'baseline_lora'}
    elif args.phase == 'all':
        names.add(selected)
    pools = {name: [] for name in names}
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(one, name, bid) for name in pools for bid in splits['holdout']]
        for f in as_completed(futures):
            name, row = f.result()
            pools[name].append(row)
    if args.phase != 'all':
        save(folder / f'secondary_judge/{args.phase}_summary.json', {
            'model': evaluator.model, 'summary': {name: summarize(rows) for name, rows in pools.items()},
            'scope': 'Complete controls only; candidate comparison not yet available'})
        return
    results = {'selected': selected, 'model': evaluator.model,
               'summary': {name: summarize(rows) for name, rows in pools.items()},
               'paired_vs_lora': paired(pools[selected], pools['baseline_lora']),
               'paired_vs_gpt_output': paired(pools[selected], pools['historical_gpt_output'])}
    save(folder / 'secondary_judge/summary.json', results)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
