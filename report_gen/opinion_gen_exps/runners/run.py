import argparse,json,sys,time,hashlib,platform,traceback,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runners.core import LocalLLM,Pipeline,digest,words,limits

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/base.json');p.add_argument('--split',choices=['dev','pilot','full','repeat'],default='pilot');p.add_argument('--limit',type=int);p.add_argument('--run',required=True);p.add_argument('--methods',nargs='+');p.add_argument('--ids',nargs='+');a=p.parse_args()
    cfg=json.loads((ROOT/a.config).read_text());methods=a.methods or cfg['methods']
    allowed={'B0','B1','B2','Ours','no_debate','no_judge','no_selection'}
    if not set(methods)<=allowed:raise ValueError('Unknown methods')
    rows=json.loads((ROOT/('configs/dev.json' if a.split=='dev' else 'ArgGenBench/data/test.json')).read_text())
    if a.split in ('pilot','repeat'):
        ids=json.loads((ROOT/f'configs/{a.split}_ids.json').read_text());byid={r['id']:r for r in rows};rows=[byid[i] for i in ids]
    if a.ids:rows=[r for r in rows if r['id'] in a.ids]
    if a.limit:rows=rows[:a.limit]
    dest=ROOT/'results'/a.run;dest.mkdir(parents=True,exist_ok=True);(dest/'traces').mkdir(exist_ok=True)
    hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((ROOT/'runners').glob('*.py'))}
    manifest={'config':cfg,'split':a.split,'ids':[r['id'] for r in rows],'methods':methods,'code_sha256':hashes,'data_sha256':hashlib.sha256((ROOT/('configs/dev.json' if a.split=='dev' else 'ArgGenBench/data/test.json')).read_bytes()).hexdigest()}
    lock=dest/'manifest.json'
    if lock.exists() and json.loads(lock.read_text())!=manifest:raise ValueError('Frozen manifest mismatch; use a new run name')
    lock.write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
    # Save exact source for reproducibility; resumes require matching hashes.
    src=dest/'source';src.mkdir(exist_ok=True)
    for name in hashes:(src/Path(name).name).write_bytes((ROOT/name).read_bytes())
    done={}
    output=dest/'outputs.jsonl'
    if output.exists():done={(r['id'],r['method']):r for r in map(json.loads,output.read_text().splitlines())}
    started=time.time()
    todo=[(row,method) for row in rows for method in methods if (row['id'],method) not in done]
    if not todo:return
    llm=LocalLLM(cfg)
    import torch,transformers
    (dest/'environment.json').write_text(json.dumps({'python':sys.version,'torch':torch.__version__,'transformers':transformers.__version__,'platform':platform.platform(),'device':torch.cuda.get_device_name(),'start_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())},indent=2))
    def worker(task,backend):
        row,method=task;key=(row['id'],method);t=time.time()
        pipe=Pipeline(backend,cfg,dest/'traces'/f'{row["id"]}_{method}.jsonl',key)
        try:
            public={k:v for k,v in row.items() if k!='reference_argument'}
            answer,details=pipe.run(public,method)
            if not answer.strip():raise ValueError('Empty answer')
            status='ok';error=None
        except Exception as e:
            answer='';details={};status='failed';error=f'{type(e).__name__}: {e}';traceback.print_exc()
        calls=[r for step in pipe.trace for r in step['responses']]
        bounds=limits(row['instruction']);wc=words(answer)
        lf=int(bounds[0]<=wc<=bounds[1]) if bounds else None
        result={'id':row['id'],'topic':row['topic'],'method':method,'status':status,'error':error,'answer':answer,'words':wc,'length_range':list(bounds) if bounds else None,'LF':lf,'details':details,'cost':{'calls':len(calls),'prompt_tokens':sum(c['prompt_tokens'] for c in calls),'completion_tokens':sum(c['completion_tokens'] for c in calls),'inference_seconds':sum(c['seconds_allocated'] for c in calls),'elapsed_seconds':time.time()-t,'token_limit_hits':sum(c['hit_token_limit'] for c in calls)}}
        print('DONE',key,status,'words',wc,'LF',result['LF'],flush=True)
        return result
    from runners.batching import run_wave
    width=cfg.get('parallel_tasks',1)
    # Preserve original wave membership on resume, even when some tasks are complete.
    all_tasks=[(row,method) for row in rows for method in methods]
    for offset in range(0,len(all_tasks),width):
        wave=all_tasks[offset:offset+width]
        if all((row['id'],method) in done for row,method in wave):continue
        # Complete tasks replay from their frozen trace; no new inference.
        results=run_wave(llm,wave,worker,max_batch=cfg.get('max_batch',10))
        for result in results:
            key=(result['id'],result['method'])
            if key in done:continue
            with output.open('a') as f:f.write(json.dumps(result,ensure_ascii=False)+'\n');f.flush()
            done[key]=result
        (dest/'progress.json').write_text(json.dumps({'completed':len(done),'planned':len(rows)*len(methods),'failures':sum(x['status']!='ok' for x in done.values()),'elapsed_seconds':time.time()-started,'last_wave_offset':offset},indent=2))
    print('GENERATION COMPLETE',a.run,flush=True)
if __name__=='__main__':main()
