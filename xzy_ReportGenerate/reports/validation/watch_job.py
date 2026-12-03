import json,time,urllib.request
from pathlib import Path
root=Path(__file__).resolve().parent
job=json.loads((root/'e2e_job.json').read_text())['job_id']
last=None
started=time.monotonic()
while time.monotonic()-started<1800:
 with urllib.request.urlopen(f'http://127.0.0.1:5000/api/report/status/{job}') as response:
  row=json.load(response)['job']
 state=(row['status'],row['stage'],row['message'])
 if state!=last:
  print(state,flush=True);last=state
 if row['status'] in {'succeeded','failed'}:
  (root/'e2e_result.json').write_text(json.dumps(row,ensure_ascii=False,indent=2))
  if row['status']=='failed':raise SystemExit(row['error'])
  assert row['arguments_ready'] and row['report_ready'] and row['structured_draft']
  assert row['stats']['writer']=='Qwen2.5-7B-Instruct-pengpai-lora-v2'
  for kind in ['arguments','report']:
   with urllib.request.urlopen(f'http://127.0.0.1:5000/api/report/{job}/{kind}.docx') as response:
    content=response.read();assert content[:2]==b'PK';(root/f'e2e_{kind}.docx').write_bytes(content)
  with urllib.request.urlopen(f'http://127.0.0.1:5000/api/report/{job}/draft.json') as response:
   draft=json.load(response);assert draft['input']==row['structured_draft']
  print('PASS: real retrieval -> agentic debate -> draft -> LoRA -> audit -> web/Word downloads',flush=True)
  break
 time.sleep(10)
else:
 raise SystemExit('E2E did not finish within 30 minutes')
