from pathlib import Path
import time,subprocess,sys,json
from orchestrate import status,BASE
r=BASE/'runs/natural_r1';cfg=json.loads((r/'config/experiment.json').read_text())
while not all((r/'generation'/m/(q+'.json')).exists() for m in ['P1','P2','P3','P4'] for q in cfg['dev_ids']):
 status();time.sleep(15)
print('INITIAL_DEV_READY',flush=True)
subprocess.run([sys.executable,str(BASE/'code/orchestrate.py')],check=True)
