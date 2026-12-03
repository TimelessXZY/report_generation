"""Fresh BF16 LoRA-v2 generation on every benchmark item, CPU batching."""
import argparse
import fcntl
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rsi.core import BENCH, append, digest, read_jsonl, save


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', type=Path, default=ROOT / 'runs/full_100_v1')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--threads', type=int, default=32)
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    folder = args.run_dir
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / '.writer.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    save(folder / 'writer_pid.json', {'pid': os.getpid(), 'started_at': time.time(), 'device': args.device})
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed
    from peft import PeftModel
    sys.path.insert(0, str(BENCH))
    from run_gpt55_baseline import build_user_prompt, split_title_article

    data_path = BENCH / 'pengpai_shelun_benchmark_100.jsonl'
    rows = read_jsonl(data_path)
    if len(rows) != 100 or len({r['benchmark_id'] for r in rows}) != 100:
        raise ValueError('Expected all 100 unique benchmark IDs')
    output = folder / 'lora_generations.jsonl'
    done_rows = read_jsonl(output)
    done = {r['benchmark_id']: r for r in done_rows}
    if len(done) != len(done_rows):
        raise ValueError('Duplicate saved generations')
    for row in rows:
        if row['benchmark_id'] in done:
            old = done[row['benchmark_id']]
            if row['instruction'] != old['instruction'] or row['input'] != old['input']:
                raise ValueError('Saved model-visible input changed')
    todo = [r for r in rows if r['benchmark_id'] not in done]
    if not todo:
        print('All 100 fresh generations already complete', flush=True)
        return
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    set_seed(42)
    model_root = Path('/home/admin2024/repos/models')
    base = model_root / 'Qwen2.5-7B-Instruct'
    adapter = model_root / 'Qwen2.5-7B-Instruct-pengpai-lora-v2'
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    prompts, lengths = {}, {}
    for row in rows:
        bid = row['benchmark_id']
        rendered = tokenizer.apply_chat_template([{'role': 'user', 'content': build_user_prompt(row)}],
                                                 tokenize=False, add_generation_prompt=True)
        length = len(tokenizer(rendered, add_special_tokens=False)['input_ids'])
        if length > 2048:
            raise ValueError(f'{bid}: input exceeds 2048; never truncate')
        prompts[bid], lengths[bid] = rendered, length
    manifest = {'benchmark_sha256': digest(data_path.read_bytes()), 'all_ids': [r['benchmark_id'] for r in rows],
                'base_model': str(base), 'adapter': str(adapter),
                'adapter_sha256': digest((adapter / 'adapter_model.safetensors').read_bytes()),
                'dtype': 'bfloat16', 'quantization': 'none', 'device': args.device,
                'do_sample': False, 'seed': 42, 'max_input_tokens': 2048, 'max_new_tokens': 2048,
                'batch_size': args.batch_size, 'threads': args.threads, 'torch': torch.__version__,
                'model_input': 'instruction + original draft only; no reference',
                'fresh_generation': True, 'historical_outputs_used': False,
                'source_sha256': digest(Path(__file__).read_bytes()),
                'order': 'increasing prompt token length; no score-based selection'}
    mf = folder / 'writer_manifest.json'
    if mf.exists() and json.loads(mf.read_text()) != manifest:
        raise ValueError('Writer protocol changed on resume')
    save(mf, manifest)
    print(f'Loading BF16 model on {args.device}; todo={len(todo)} batch_size={args.batch_size} threads={args.threads}', flush=True)
    started = time.monotonic()
    model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, dtype=torch.bfloat16,
                 attn_implementation='sdpa', device_map={'': args.device})
    model = PeftModel.from_pretrained(model, adapter, local_files_only=True, device_map={'': args.device}).to(args.device).eval()
    print(f'Model loaded in {time.monotonic()-started:.1f}s on {args.device}', flush=True)
    eos = {tokenizer.eos_token_id}
    im_end = tokenizer.convert_tokens_to_ids('<|im_end|>')
    if isinstance(im_end, int) and im_end >= 0:
        eos.add(im_end)
    todo.sort(key=lambda r: (lengths[r['benchmark_id']], r['benchmark_id']))
    total_started = time.monotonic()
    for offset in range(0, len(todo), args.batch_size):
        batch = todo[offset:offset+args.batch_size]
        inputs = tokenizer([prompts[r['benchmark_id']] for r in batch], return_tensors='pt',
                           padding=True, add_special_tokens=False).to(args.device)
        width = inputs['input_ids'].shape[1]
        batch_started = time.monotonic()
        print('START batch=' + str(offset//args.batch_size+1) + ' ids=' + ','.join(r['benchmark_id'] for r in batch), flush=True)
        with torch.inference_mode():
            outputs = model.generate(**inputs, do_sample=False, max_new_tokens=2048,
                    eos_token_id=list(eos), pad_token_id=tokenizer.pad_token_id, use_cache=True)
        if args.device.startswith('cuda'):
            torch.cuda.synchronize()
        seconds = time.monotonic() - batch_started
        result_tokens = 0
        for row, ids_tensor in zip(batch, outputs[:, width:]):
            ids = ids_tensor.tolist()
            stop = next((i for i, token in enumerate(ids) if token in eos), None)
            truncated = stop is None and len(ids) >= 2048
            if stop is not None:
                ids = ids[:stop+1]
            raw = tokenizer.decode(ids, skip_special_tokens=True).strip()
            title, article = split_title_article(raw)
            result_tokens += len(ids)
            generation = {'benchmark_id': row['benchmark_id'], 'model': 'Qwen2.5-7B-Instruct-pengpai-lora-v2-fresh-greedy',
                          'instruction': row['instruction'], 'input': row['input'],
                          'candidate_output': {'title': title, 'article': article, 'raw_output': raw},
                          'inference': {'batch_index': offset//args.batch_size+1,
                              'batch_size': len(batch), 'prompt_tokens': lengths[row['benchmark_id']],
                              'completion_tokens': len(ids), 'batch_seconds': seconds,
                              'truncated': truncated, 'generated_at': time.time(),
                              'do_sample': False, 'device': args.device, 'dtype': 'bfloat16'}}
            save(folder / 'lora' / (row['benchmark_id']+'.json'), generation)
            append(output, generation)
            done[row['benchmark_id']] = generation
        save(folder / 'generation_progress.json', {'completed': len(done), 'total': 100,
              'last_batch_seconds': seconds, 'last_batch_tokens': result_tokens,
              'last_batch_tokens_per_second': result_tokens / seconds,
              'elapsed_seconds_this_process': time.monotonic()-total_started,
              'updated_at': time.time()})
        print(f'DONE completed={len(done)}/100 batch_seconds={seconds:.1f} tok_s={result_tokens/seconds:.2f}', flush=True)
    print('COMPLETE: all 100 newly generated LoRA articles saved', flush=True)
    save(folder / 'writer_complete.json', {'completed': 100, 'finished_at': time.time(), 'device': args.device})


if __name__ == '__main__':
    main()
