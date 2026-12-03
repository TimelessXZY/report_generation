"""Freeze a predeclared prefix for interim scoring while the parent run continues."""
import argparse,json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('parent');p.add_argument('target');p.add_argument('--n',type=int,default=4);a=p.parse_args()
src=ROOT/'results'/a.parent;dest=ROOT/'results'/a.target
if dest.exists():raise SystemExit('Target already exists')
m=json.loads((src/'manifest.json').read_text());ids=m['ids'][:a.n];methods=m['methods'];rows=[json.loads(l) for l in (src/'outputs.jsonl').read_text().splitlines()];rows=[r for r in rows if r['id'] in ids]
if len(rows)!=len(ids)*len(methods) or len({(r['id'],r['method']) for r in rows})!=len(rows):raise SystemExit('Prefix not complete')
dest.mkdir();m['ids']=ids;m['interim_parent']=a.parent;m['selection']='Predeclared first four pilot IDs, no outcome selection'
(dest/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2));(dest/'outputs.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
for name in ('environment.json',):
 if (src/name).exists():shutil.copy2(src/name,dest/name)
print('Frozen interim subset:',len(rows),'outputs')
