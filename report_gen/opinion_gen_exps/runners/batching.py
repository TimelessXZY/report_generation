"""Deterministic synchronous waves: every active task submits once before inference."""
from concurrent.futures import Future,ThreadPoolExecutor
from queue import Queue
from runners.core import digest
class Proxy:
    def __init__(self,q,index):self.q=q;self.index=index
    def batch(self,prompts,cap,temperature,seed):
        f=Future();self.q.put(('request',self.index,(prompts,cap,temperature,seed,f)))
        return f.result()

def run_wave(llm,tasks,worker,max_batch=10):
    q=Queue();active=len(tasks);pending={};results={}
    def run(i,task):
        try:results[i]=worker(task,Proxy(q,i))
        finally:q.put(('done',i,None))
    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        futures=[pool.submit(run,i,task) for i,task in enumerate(tasks)]
        while active:
            kind,i,payload=q.get()
            if kind=='done':active-=1
            else:pending[i]=payload
            if pending and len(pending)==active:
                grouped={}
                for i,(prompts,cap,temp,seed,f) in sorted(pending.items()):
                    for j,p in enumerate(prompts):grouped.setdefault((cap,temp),[]).append((i,j,p,seed))
                answers={i:[None]*len(p[0]) for i,p in pending.items()}
                try:
                    for (cap,temp),jobs in sorted(grouped.items()):
                        for offset in range(0,len(jobs),max_batch):
                            chunk=jobs[offset:offset+max_batch]
                            seed=int(digest([(i,j,s) for i,j,p,s in chunk])[:8],16)%2147483647
                            out=llm.batch([p for i,j,p,s in chunk],cap,temp,seed)
                            for (i,j,p,s),r in zip(chunk,out):
                                r['batch_seed']=seed;r['batch_size']=len(chunk);answers[i][j]=r
                    for i,p in pending.items():p[4].set_result(answers[i])
                except Exception as e:
                    for p in pending.values():p[4].set_exception(e)
                pending={}
        for f in futures:f.result()
    return [results[i] for i in range(len(tasks))]
