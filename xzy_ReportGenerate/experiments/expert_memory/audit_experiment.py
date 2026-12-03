import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from .core import audit_claims
from .experiment import LiveLLM
p=Path('reports/validation/expert_memory/live_results.json')
data=json.loads(p.read_text())
def run(row):
    result=audit_claims(LiveLLM(),row['claims'],[{'id':'p1','text':row['evidence']}],[{'instruction':data['rule']}])
    return dict(topic=row['topic'],**result)
with ThreadPoolExecutor(max_workers=2) as pool:
    results=list(pool.map(run,[r for r in data['results'] if r['mode']=='memory' and 'claims' in r]))
Path('reports/validation/expert_memory/audit_results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
for r in results:print(r['topic'],r['status'])
