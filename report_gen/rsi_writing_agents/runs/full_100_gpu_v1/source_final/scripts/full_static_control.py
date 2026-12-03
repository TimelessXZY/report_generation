"""Score the 100 static GPT controls alongside the fresh-writing pipeline.

Shares the same run-scoped budget, API cache, prompt and artifact schema; does
not select candidates or request GPT inference. One additional request at a time.
"""
import fcntl
import json
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rsi.core import BENCH,append,digest,read_jsonl,save
from rsi.evaluation import ExternalEvaluator
from full_benchmark import FullBenchmark,JSONClient


class ControlAdapter:
    judge=FullBenchmark.judge
    path=FullBenchmark.path


def main():
    folder=ROOT/'runs/full_100_gpu_v1'
    lock=(folder/'.static_control.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=json.loads((folder/'evaluation_manifest.json').read_text())
    runner=ControlAdapter()
    runner.folder=folder
    runner.data={r['benchmark_id']:r for r in read_jsonl(BENCH/'pengpai_shelun_benchmark_100.jsonl')}
    gpt={r['benchmark_id']:r for r in read_jsonl(BENCH/'results/gpt-5.5_generations.jsonl')}
    if set(gpt)!=set(runner.data) or len(gpt)!=100:
        raise ValueError('Control set mismatch')
    runner.client=JSONClient(folder/'api',max_calls=600,max_tokens=3500000,budget_scope=folder)
    runner.evaluator=ExternalEvaluator(runner.client)
    if runner.evaluator.model!=manifest['judge_model'] or runner.evaluator.prompt_hash!=manifest['judge_prompt_sha256']:
        raise ValueError('Control worker protocol differs from frozen full run')
    save(folder/'control_worker_manifest.json',{'source_sha256':digest(Path(__file__).read_bytes()),
          'workers':1,'budget_shared_with_main':True,'judge_model':runner.evaluator.model,
          'source':'static historical articles only; no GPT requests'})
    for bid in runner.data:
        path=runner.path(bid,'gpt_judgment')
        if path.exists():
            continue
        for attempt in range(5):
            if runner.client.rate_blocked:
                print('Control rate cooldown: 60 seconds',flush=True)
                time.sleep(60)
                runner.client.rate_blocked=False
                runner.client.rate_failures=0
            try:
                row=runner.data[bid]
                if gpt[bid]['input']!=row['input'] or gpt[bid]['instruction']!=row['instruction']:
                    raise ValueError('Static control input differs')
                save(path,runner.judge(bid,gpt[bid]['candidate_output'],'gpt-5.5-static-historical-output'))
                print('COMPLETE static control '+bid,flush=True)
                break
            except Exception as exc:
                append(folder/'control_errors.jsonl',{'benchmark_id':bid,'error_type':type(exc).__name__,
                       'error':str(exc)[:200],'time':time.time()})
                if 'Hard API budget' in str(exc) or attempt==4:
                    raise
                time.sleep(15)
    save(folder/'control_worker_complete.json',{'count':100,'completed_at':time.time()})


if __name__=='__main__':
    main()
