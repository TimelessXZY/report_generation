"""Read-only full-run progress; no model calls or partial score means."""
import json
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rsi.core import read_jsonl

folder=ROOT/'runs/full_100_gpu_v1'
events=read_jsonl(folder/'api/api_ledger.jsonl')
status={'generated':len(list((folder/'lora').glob('*.json'))),
        'baseline_judged':len(list((folder/'items').glob('*/lora_judgment.json'))),
        'harness_complete':len(list((folder/'items').glob('*/harness_judgment.json'))),
        'static_gpt_judged':len(list((folder/'items').glob('*/gpt_judgment.json'))),
        'api_attempts':sum(e['event']=='reserve' for e in events),
        'api_failures':sum(e['event']=='failure' for e in events),
        'known_tokens':sum(e.get('usage',{}).get('total_tokens',0) for e in events),
        'service_restored':(folder/'service_restored.json').exists(),
        'all_done':(folder/'result.json').exists()}
if events:
    status['evaluation_minutes']=round((time.time()-events[0]['time'])/60,1)
print(json.dumps(status,ensure_ascii=False))
