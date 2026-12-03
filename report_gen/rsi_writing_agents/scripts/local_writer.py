"""Fresh LoRA smoke experiment without touching the resident production model.

Run: PYTHONPATH=.deps:. python scripts/local_writer.py --quantized --limit 2
NF4 is explicitly a different inference condition from the historical BF16 run.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rsi.core import BENCH, append, digest, read_jsonl, save


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--quantized', action='store_true')
    p.add_argument('--limit', type=int, default=2)
    p.add_argument('--split', default=ROOT / 'runs/pilot_v1/split_manifest.json', type=Path)
    p.add_argument('--output', default=ROOT / 'runs/local_nf4_smoke/generations.jsonl', type=Path)
    args = p.parse_args()
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel
    sys.path.insert(0, str(BENCH))
    from run_gpt55_baseline import build_user_prompt, split_title_article
    model_root = Path('/home/admin2024/repos/models')
    base_path = model_root / 'Qwen2.5-7B-Instruct'
    adapter = model_root / 'Qwen2.5-7B-Instruct-pengpai-lora-v2'
    ids = json.loads(args.split.read_text())['dev'][:args.limit]
    data = {r['benchmark_id']: r for r in read_jsonl(BENCH / 'pengpai_shelun_benchmark_100.jsonl')}
    done = {r['benchmark_id'] for r in read_jsonl(args.output)}
    todo = [bid for bid in ids if bid not in done]
    if not todo:
        return
    torch.set_num_threads(16)
    tokenizer = AutoTokenizer.from_pretrained(base_path, local_files_only=True)
    kwargs = dict(local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa')
    if args.quantized:
        free, _ = torch.cuda.mem_get_info()
        print(f'Free CUDA {free / 2**30:.2f} GiB; no existing process will be stopped', flush=True)
        if free < 5.6 * 2**30:
            raise RuntimeError('Insufficient GPU headroom for separate NF4 smoke')
        kwargs.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True,
            bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16), device_map={'': 0})
    else:
        kwargs['device_map'] = {'': 'cpu'}
    started = time.monotonic()
    model = AutoModelForCausalLM.from_pretrained(base_path, **kwargs)
    model = PeftModel.from_pretrained(model, adapter, local_files_only=True,
                                    device_map={'': 0 if args.quantized else 'cpu'}).eval()
    if not args.quantized:
        model = model.to('cpu')
    save(args.output.parent / 'manifest.json', {'base_model': str(base_path), 'adapter': str(adapter),
         'adapter_sha256': digest((adapter / 'adapter_model.safetensors').read_bytes()),
         'quantization': 'NF4 double quant' if args.quantized else 'none',
         'device': 'cuda:0' if args.quantized else 'cpu', 'dtype': 'bfloat16',
         'do_sample': False, 'max_input_tokens': 2048, 'max_new_tokens': 2048,
         'torch': torch.__version__, 'loaded_seconds': time.monotonic() - started})
    for bid in todo:
        row = data[bid]
        text = tokenizer.apply_chat_template([{'role': 'user', 'content': build_user_prompt(row)}],
                                             tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors='pt', add_special_tokens=False)
        width = inputs['input_ids'].shape[1]
        if width > 2048:
            raise ValueError('Input exceeds budget; no silent truncation')
        inputs = inputs.to('cuda:0' if args.quantized else 'cpu')
        started = time.monotonic()
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=2048, do_sample=False,
                                    pad_token_id=tokenizer.eos_token_id)
        generated = output[0, width:]
        raw = tokenizer.decode(generated, skip_special_tokens=True).strip()
        title, article = split_title_article(raw)
        append(args.output, {'benchmark_id': bid, 'model': 'LoRA-v2-NF4-greedy' if args.quantized else 'LoRA-v2-BF16-CPU-greedy',
               'instruction': row['instruction'], 'input': row['input'],
               'candidate_output': {'title': title, 'article': article, 'raw_output': raw},
               'inference': {'prompt_tokens': width, 'completion_tokens': len(generated),
                             'truncated': len(generated) >= 2048 and generated[-1].item() != tokenizer.eos_token_id,
                             'seconds': time.monotonic() - started}})
        print(bid, len(generated), round(time.monotonic() - started, 2), flush=True)


if __name__ == '__main__':
    main()
