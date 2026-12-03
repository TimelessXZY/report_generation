"""Refresh derived local score tables without changing generation or judging."""
import json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
run=sys.argv[1]
while True:
    dest=ROOT/'results'/run
    if (dest/'outputs.jsonl').exists():
        try:
            subprocess.run([sys.executable,str(ROOT/'evaluation/score.py'),'summary',run],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True)
            p=json.loads((dest/'progress.json').read_text())
            if p['completed']>=p['planned']:break
        except (ValueError,OSError,subprocess.CalledProcessError):pass
    time.sleep(45)
