"""Score the separate fresh local smoke outputs, keeping inference conditions explicit."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rsi.api import Client
from rsi.core import BENCH, read_jsonl, save
from rsi.evaluation import ExternalEvaluator, summarize


def main():
    directory = ROOT / 'runs/local_bf16_cpu_smoke'
    evaluator = ExternalEvaluator(Client(directory, max_calls=8, max_tokens=100000))
    benchmark = {r['benchmark_id']: r for r in read_jsonl(BENCH / 'pengpai_shelun_benchmark_100.jsonl')}
    results = []
    for row in read_jsonl(directory / 'generations.jsonl'):
        bid = row['benchmark_id']
        target = directory / (bid + '.judgment.json')
        if target.exists():
            result = json.loads(target.read_text())
        else:
            source = benchmark[bid]
            if row['inference']['truncated']:
                raise ValueError('Fresh output truncated')
            result = evaluator.evaluate({'instruction': source['instruction'], 'input': source['input']},
                                        source['reference_output'], row['candidate_output'])
            result['benchmark_id'] = bid
            save(target, result)
        results.append(result)
        print(bid, result['judgment']['final_total'], flush=True)
    if len(results) != 2:
        raise ValueError('Expected both preregistered smoke outputs')
    save(directory / 'summary.json', summarize(results))


if __name__ == '__main__':
    main()
