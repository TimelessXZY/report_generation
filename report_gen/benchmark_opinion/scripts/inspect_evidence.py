import json,hashlib,sys
from pathlib import Path
E=Path(__file__).resolve().parents[1]/'evidence_v1'
m=json.loads((E/'annotations/candidate_urls.json').read_text())
for n in sys.argv[1:]:
 for u in m[n]:
  p=E/'sources'/(hashlib.sha256(u.encode()).hexdigest()[:16]+'.json')
  if p.exists():
   r=json.loads(p.read_text());print('\nQUESTION',n,r['source_id'],r.get('title'),r.get('status'))
   print('\n'.join(str(x['pid'])+' '+x['text'][:150]+('…' if len(x['text'])>150 else '') for x in r.get('paragraphs',[])))
