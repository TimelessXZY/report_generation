"""Apply the already frozen strategy to two preregistered fresh CPU outputs."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rsi.api import Client
from rsi.core import BENCH, read_jsonl, save
from rsi.evaluation import ExternalEvaluator, paired, summarize
from rsi.task import WritingTaskAgent


def main():
    directory = ROOT / 'runs/local_bf16_cpu_smoke'
    frozen = json.loads((ROOT / 'runs/pilot_v2/frozen_candidate.json').read_text())
    client = Client(directory, max_calls=16, max_tokens=180000)
    evaluator = ExternalEvaluator(client)
    data = {r['benchmark_id']: r for r in read_jsonl(BENCH / 'pengpai_shelun_benchmark_100.jsonl')}
    before, after = [], []
    for row in read_jsonl(directory / 'generations.jsonl'):
        bid = row['benchmark_id']
        target = directory / (bid + '.repaired.json')
        original = json.loads((directory / (bid + '.judgment.json')).read_text())
        before.append(original)
        if target.exists():
            result = json.loads(target.read_text())
        else:
            generation = WritingTaskAgent(client, frozen['config']).run(row['input'], row['candidate_output'])
            save(directory / (bid + '.repair_generation.json'), generation)
            source = data[bid]
            result = evaluator.evaluate({'instruction': source['instruction'], 'input': source['input']},
                                        source['reference_output'], generation['candidate_output'])
            result.update({'benchmark_id': bid, 'generation': generation})
            save(target, result)
        after.append(result)
        print(bid, original['judgment']['final_total'], result['judgment']['final_total'], flush=True)
    if len(after) != 2:
        raise ValueError('Expected both fresh samples')
    save(directory / 'transfer_summary.json', {'frozen_strategy': frozen['id'],
         'count': 2, 'before': summarize(before), 'after': summarize(after),
         'paired': paired(after, before), 'caveat': 'Exploratory n=2; topics already in development split.'})


if __name__ == '__main__':
    main()
