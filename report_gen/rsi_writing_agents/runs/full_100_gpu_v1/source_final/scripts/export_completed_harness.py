"""Publish complete 100-item primary results while static controls may continue."""
import copy
import json
import sys
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rsi.core import BENCH,digest,read_jsonl,save
from rsi.evaluation import paired,summarize
from run_gpt55_judge import write_summary


def main():
    folder=ROOT/'runs/full_100_gpu_v1'
    data=read_jsonl(BENCH/'pengpai_shelun_benchmark_100.jsonl')
    config=json.loads((folder/'frozen_harness.json').read_text())['config']
    prefixes={'lora':'Qwen2.5-7B-Instruct-pengpai-lora-v2-fresh-greedy-20261017',
              'harness':'Qwen2.5-7B-Instruct-pengpai-lora-v2-harness-fixed-v1-fresh-greedy-20261017'}
    all_judgments={}
    for kind,prefix in prefixes.items():
        generations=[];judgments=[]
        for source in data:
            bid=source['benchmark_id']
            row=copy.deepcopy(json.loads((folder/'lora'/(bid+'.json')).read_text()))
            row['model']='Qwen2.5-7B-Instruct-pengpai-lora-v2-fresh-greedy'
            if kind=='harness':
                trace=folder/'items'/bid/'harness_generation.json'
                repair=json.loads(trace.read_text())
                row['candidate_output']=repair['candidate_output']
                row['model']='Qwen2.5-7B-Instruct-pengpai-lora-v2+harness-fixed-v1'
                row['harness']={'config_sha256':digest(config),'trace_path':str(trace),'quality_status':repair['quality_status']}
            row['reference_output']=source['reference_output'];row['metadata']=source.get('metadata',{})
            row['model_path']='/home/admin2024/repos/models/Qwen2.5-7B-Instruct'
            row['adapter_path']='/home/admin2024/repos/models/Qwen2.5-7B-Instruct-pengpai-lora-v2'
            inf=row['inference'];inf['latency_seconds']=inf['batch_seconds']
            inf['usage']={'prompt_tokens':inf['prompt_tokens'],'completion_tokens':inf['completion_tokens'],
                          'total_tokens':inf['prompt_tokens']+inf['completion_tokens']}
            inf['generation_config']={'do_sample':False,'max_new_tokens':2048,'seed':42,'dtype':'bfloat16','device':'cuda:0'}
            inf['finish_reason']='length' if inf['truncated'] else 'stop'
            inf['generated_at']=datetime.fromtimestamp(inf['generated_at'],timezone.utc).isoformat()
            generations.append(row)
            scored=json.loads((folder/'items'/bid/(kind+'_judgment.json')).read_text())
            judgments.append({'benchmark_id':bid,'generator_model':row['model'],'judge_model':scored['judge_model'],
                'judgment':scored['judgment'],'judge_inference':scored['judge_inference'],'metadata':source.get('metadata',{})})
        assert len(generations)==len(judgments)==100
        for suffix,rows in [('generations',generations),('judgments',judgments)]:
            path=BENCH/'results'/(prefix+'_'+suffix+'.jsonl')
            text=''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in rows)
            if path.exists() and path.read_text()!=text:
                raise ValueError('Refuse to replace different existing exported article/score file')
            temp=path.with_suffix('.jsonl.tmp');temp.write_text(text);temp.replace(path)
        summary=write_summary(BENCH/'results'/(prefix+'_baseline_summary.json'),judgments,generations)
        summary['limitations']=['Single Qwen72B judge pass per distinct article; identical articles reuse one evaluation.',
             'Primary judge and editor use the same model; not comparable to historical GPT scores.']
        summary['run_dir']=str(folder)
        save(BENCH/'results'/(prefix+'_baseline_summary.json'),summary)
        all_judgments[kind]=judgments
    result={'count':100,'summaries':{k:summarize(v) for k,v in all_judgments.items()},
            'paired':paired(all_judgments['harness'],all_judgments['lora']),
            'scope':'Complete requested primary evaluation; static GPT control may still be running.'}
    save(folder/'primary_100_result.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
