"""Append manually authored assistant judgments with strict duplicate/label checks."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('file');a=p.parse_args();dest=ROOT/'results'/a.run/'evaluation';mapping=json.loads((dest/'mapping.private.json').read_text());out=dest/'judgments.jsonl';existing=[json.loads(l) for l in out.read_text().splitlines()] if out.exists() else [];seen={r['pair_id'] for r in existing};new=json.loads(Path(a.file).read_text())
for r in new:
 if r['pair_id'] in seen or r['pair_id'] not in mapping:raise ValueError('Unknown/duplicate pair')
 if r['dimension']!=mapping[r['pair_id']]['dimension'] or r['winner'] not in ('A','B','tie') or not isinstance(r.get('reason'),str) or not r['reason'].strip():raise ValueError('Invalid judgment')
 seen.add(r['pair_id'])
with out.open('a') as f:
 for r in new:f.write(json.dumps(r,ensure_ascii=False)+'\n')
print('Imported',len(new),'total',len(seen),'expected',len(mapping))
