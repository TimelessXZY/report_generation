"""Export the completed fresh GPU LoRA outputs using the benchmark schema."""
import copy
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rsi.core import BENCH,read_jsonl,save,digest


def main():
    folder=ROOT/'runs/full_100_gpu_v1'
    data=read_jsonl(BENCH/'pengpai_shelun_benchmark_100.jsonl')
    all_rows={r['benchmark_id']:r for r in read_jsonl(folder/'lora_generations.jsonl')}
    if len(all_rows)!=100 or set(all_rows)!={r['benchmark_id'] for r in data}:
        raise ValueError('Export requires all 100 new articles')
    manifest=json.loads((folder/'writer_manifest.json').read_text())
    if manifest['device']!='cuda:0' or manifest['quantization']!='none':
        raise ValueError('Expected actual unquantized GPU execution')
    out=[]
    for source in data:
        row=copy.deepcopy(all_rows[source['benchmark_id']])
        if row['input']!=source['input'] or row['instruction']!=source['instruction'] or row['inference']['truncated']:
            raise ValueError('Input mismatch or truncated article')
        row['model']='Qwen2.5-7B-Instruct-pengpai-lora-v2-fresh-greedy'
        row['reference_output']=source['reference_output']
        row['metadata']=source.get('metadata',{})
        row['model_path']='/home/admin2024/repos/models/Qwen2.5-7B-Instruct'
        row['adapter_path']='/home/admin2024/repos/models/Qwen2.5-7B-Instruct-pengpai-lora-v2'
        inf=row['inference']
        inf['latency_seconds']=inf['batch_seconds']
        inf['usage']={'prompt_tokens':inf['prompt_tokens'],'completion_tokens':inf['completion_tokens'],
                      'total_tokens':inf['prompt_tokens']+inf['completion_tokens']}
        inf['generation_config']={'do_sample':False,'max_new_tokens':2048,'seed':42,'dtype':'bfloat16','device':'cuda:0'}
        inf['finish_reason']='stop'
        inf['generated_at']=datetime.fromtimestamp(inf['generated_at'],timezone.utc).isoformat()
        out.append(row)
    path=BENCH/'results/Qwen2.5-7B-Instruct-pengpai-lora-v2-fresh-greedy-20261017_generations.jsonl'
    content=''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in out)
    if path.exists() and path.read_text()!=content:
        raise ValueError('Refuse to overwrite different existing benchmark outputs')
    temp=path.with_suffix('.jsonl.tmp');temp.write_text(content);temp.replace(path)
    save(folder/'fresh_export.json',{'path':str(path),'count':100,'sha256':digest(path.read_bytes()),
           'metadata_note':'Internal writer model tag inherited CPU wording; exported model tag normalized. Actual device in every row and writer manifest is cuda:0. Article/input text unchanged.'})
    print(path)


if __name__=='__main__':
    main()
