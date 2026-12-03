"""Sequential GPU jobs with guaranteed service restart on normal exit/failure/signals."""
import argparse,json,os,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runners.service_control import restore
child=None

def stop(sig,frame):
    global child
    if child and child.poll() is None:
        child.terminate()
        try:child.wait(timeout=30)
        except subprocess.TimeoutExpired:child.kill();child.wait()
    raise SystemExit(128+sig)

def main():
    global child
    p=argparse.ArgumentParser();p.add_argument('--plan',required=True);a=p.parse_args();jobs=json.loads((ROOT/a.plan).read_text())
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        for job in jobs:
            print('START',job,flush=True)
            with (ROOT/'results'/f'{job["run"]}.console.log').open('ab') as log:
                args=[sys.executable,'-u','runners/run.py','--config',job['config'],'--split',job['split'],'--run',job['run']]
                if job.get('limit'):args+=['--limit',str(job['limit'])]
                if job.get('methods'):args+=['--methods',*job['methods']]
                child=subprocess.Popen(args,cwd=ROOT,stdout=log,stderr=log);code=child.wait()
            subprocess.run([sys.executable,'evaluation/score.py','summary',job['run']],cwd=ROOT,check=True)
            if code:raise RuntimeError(f'Runner failed with {code}')
            if job['split']!='dev':subprocess.run([sys.executable,'evaluation/score.py','export',job['run']],cwd=ROOT,check=True)
    finally:restore()
if __name__=='__main__':main()
