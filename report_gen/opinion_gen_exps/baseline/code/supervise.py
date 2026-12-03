"""User-service supervision of an already running experiment; never duplicate workers."""
import argparse,os,subprocess,sys,time,json
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--adopt-pid',type=int,required=True);a=p.parse_args()
def command(pid):
 try:return (Path('/proc')/str(pid)/'cmdline').read_bytes().split(b'\0')
 except OSError:return []
def is_controller(pid):
 args=command(pid);return len(args)>1 and args[1]==str(BASE/'code/orchestrate.py').encode()
print('ADOPT',a.adopt_pid,flush=True)
while is_controller(a.adopt_pid):time.sleep(15)
if (BASE/'results/公开baseline补充实验报告.md').exists():print('ALREADY_COMPLETE',flush=True);sys.exit(0)
# On a terminal-session loss, children may outlive the old controller. Avoid
# duplicate requests; terminate only an idle evaluation watcher after generation ends.
for _ in range(240):
 active=[]
 for p in Path('/proc').iterdir():
  if not p.name.isdigit():continue
  args=command(int(p.name))
  if len(args)>1 and args[1].decode(errors='ignore') in [str(BASE/'code/generate.py'),str(BASE/'code/run_ours.py')]:active.append(int(p.name))
 if not active:break
 time.sleep(15)
else:raise RuntimeError('Orphan generators still active; no duplicate launch')
# Existing evaluator could still write records; do not run a second watcher.
import signal
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 args=command(int(p.name))
 if len(args)>1 and args[1]==str(BASE/'code/evaluate.py').encode():
  os.kill(int(p.name),signal.SIGTERM)
  print('STOP_ORPHAN_EVALUATOR',p.name,'successful cached records retained; in-flight usage may be missing',flush=True)
with (BASE/'orchestration_resume.log').open('a') as log:
 print('RESUME_FROM_SAVED_OUTPUTS',flush=True)
 subprocess.run([sys.executable,str(BASE/'code/orchestrate.py')],stdout=log,stderr=subprocess.STDOUT,check=True)
print('COMPLETE',flush=True)
