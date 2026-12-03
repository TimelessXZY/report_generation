"""On GPU job exit, consolidate verified interim judgments and append actual status."""
import json,subprocess,sys,time,urllib.request,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
run=sys.argv[1];pid=int(sys.argv[2]);dest=ROOT/'results'/run
while True:
    try:
        state=Path(f'/proc/{pid}/stat').read_text().split()[2]
        if state=='Z':break
    except FileNotFoundError:break
    time.sleep(15)
progress=json.loads((dest/'progress.json').read_text()) if (dest/'progress.json').exists() else {}
complete=progress.get('completed')==progress.get('planned') and bool(progress)
source=ROOT/'results/pilot_v4_first4/evaluation';target=dest/'evaluation'
transferred=False
if complete and (target/'packets.jsonl').exists():
    old={r['pair_id']:r for r in map(json.loads,(source/'packets.jsonl').read_text().splitlines())}
    new={r['pair_id']:r for r in map(json.loads,(target/'packets.jsonl').read_text().splitlines())}
    judgments=[json.loads(l) for l in (source/'judgments.jsonl').read_text().splitlines()]
    assert all(old[j['pair_id']]==new[j['pair_id']] for j in judgments),'Interim packet mismatch'
    if not (target/'judgments.jsonl').exists():
        (target/'judgments.jsonl').write_text((source/'judgments.jsonl').read_text())
        metadata=json.loads((source/'judge_metadata.json').read_text());metadata['coverage']='Only predeclared first four IDs; remaining pairs unjudged';(target/'judge_metadata.json').write_text(json.dumps(metadata,indent=2));transferred=True
subprocess.run([sys.executable,'evaluation/score.py','summary',run],cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
healthy=False
for _ in range(6):
    try:
        healthy=urllib.request.urlopen('http://127.0.0.1:5000/',timeout=3).status==200
        if healthy:break
    except Exception:pass
    time.sleep(5)
status={'generation_complete':complete,'progress':progress,'service_http_200':healthy,'interim_judgments_transferred':transferred,'external_full_evaluation_complete':False,'updated_local':time.strftime('%Y-%m-%d %H:%M:%S')}
(dest/'completion_status.json').write_text(json.dumps(status,indent=2))
with (ROOT/'EXPERIMENT_LOG.md').open('a') as f:
    f.write('\n## 自动结束记录 '+time.strftime('%Y-%m-%d %H:%M:%S')+'\n\n')
    f.write(f'- 有效运行 `{run}`；生成完整：{complete}；进度：{progress.get("completed")}/{progress.get("planned")}；原服务HTTP 200：{healthy}。\n')
    f.write('- 外评分仅预先固定4题；其余题目IF/Quality/Overall尚未评分，不能把下面局部外评分当成50题最终成绩。\n\n')
    if (dest/'SUMMARY.md').exists():f.write((dest/'SUMMARY.md').read_text()+'\n')
print(json.dumps(status),flush=True)
