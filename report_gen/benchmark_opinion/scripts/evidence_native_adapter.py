"""Use a supplied project LLM. Importing this module performs no network/model calls."""
from dataclasses import asdict
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def load_task(question_id):
 for line in (ROOT/'evidence_v1/data/native_inputs.jsonl').read_text().splitlines():
  row=json.loads(line)
  if row['id']==question_id:return row['native_input']
 raise KeyError(question_id)
def run(question_id,llm,output_path,project_root='/home/admin2024/repos/xzy_ReportGenerate',debate_rounds=2):
 sys.path.insert(0,project_root)
 from modules.agentic_report.workflow import run_agentic_report_game
 payload=load_task(question_id)
 result=run_agentic_report_game(**payload,llm=llm,debate_rounds=debate_rounds)
 # Avoid GameResult.to_debug_dict(): it truncates evidence text to 120 chars.
 record={'id':question_id,'input_version':'evidence_v1','native_result':asdict(result),'opinions':[{'claim':c.title,'reasoning':c.explanation,'evidence_ids':[e.paragraph_id for e in c.evidence_refs],'role':c.role,'stance':c.stance,'confidence':c.confidence} for c in result.claims]}
 path=Path(output_path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
 return result
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description='Print one native input without calling an LLM');p.add_argument('--id',default='PP-OP-006');a=p.parse_args()
 print(json.dumps(load_task(a.id),ensure_ascii=False,indent=2))
