"""Restore the explicitly authorized temporarily stopped service; never print its environment."""
import json, subprocess, pathlib, urllib.request
ROOT=pathlib.Path(__file__).resolve().parents[1]
def restore():
    try:
        urllib.request.urlopen('http://127.0.0.1:5000/',timeout=3)
        print('Service already responding on port 5000');return
    except Exception:pass
    p=ROOT/'results/service_restore.private.json'
    cfg=json.loads(p.read_text())
    with open(ROOT/'results/service_restored.log','ab') as log:
        proc=subprocess.Popen(cfg['argv'],cwd=cfg['cwd'],env=cfg['env'],stdout=log,stderr=log,start_new_session=True)
    (ROOT/'results/service_restored.pid').write_text(str(proc.pid))
    print('Service restart PID',proc.pid)
if __name__=='__main__':restore()
