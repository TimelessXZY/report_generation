"""Real inference checks for both writers using saved real upstream evidence."""
import json
from pathlib import Path
from modules.agentic_report.models import Claim, EvidenceRef, FactVerdict, GameResult
from modules.plan_write_agent import PlanWriteAgent
from models_inference.api_model import APIModel
from tweet_clustering_report_clean import load_prompt
from webapp import config

root=Path('reports/validation')
state=json.loads((root/'e2e_result.json').read_text())
artifacts=Path(state['stats']['artifacts_dir'])
debug=json.loads((artifacts/'agentic_shelun.json').read_text())
source_rows=json.loads((artifacts/'retrieved_paragraphs.json').read_text())
byid={str(row.get('content_id') or row['id']):row for row in source_rows}
claims=[]
for c in debug['claims']:
 refs=[]
 for ref in c['evidence_refs']:
  p=byid[str(ref['paragraph_id'])]
  refs.append(EvidenceRef(str(ref['paragraph_id']),ref['article_id'],p['text'][:400],ref['score']))
 claims.append(Claim(c['id'],c['cluster_id'],c['role'],c['title'],c['explanation'],refs,c['stance'],c['confidence']))
verdicts=[FactVerdict(**v) for v in debug['fact_verdicts']]
clusters=[]
for cluster in debug['final_clusters']:
 cluster['tweets']=[p for p in source_rows if any(c.cluster_id==cluster['id'] and str(p.get('content_id') or p['id']) in [e.paragraph_id for e in c.evidence_refs] for c in claims)]
 clusters.append(cluster)
game=GameResult(claims,[],verdicts,clusters,debug['editorial_plan'])
llm=APIModel(config.REPORT_LLM_MODEL,config.REPORT_LLM_API_KEY,config.REPORT_LLM_API_URL)
agent=PlanWriteAgent(llm,load_prompt,max_workers=4)
for mode in ['api','lora']:
 folder=root/f'{mode}_writer';folder.mkdir(exist_ok=True)
 print(f'START {mode}',flush=True)
 result=agent.generate(state['query'],'shelun',clusters,editorial_plan=game.editorial_plan,game_result=game,artifacts_dir=folder,
                       writing_mode=mode,progress=lambda stage,msg:print(stage,msg,flush=True))
 assert result['final_text'].strip()
 assert result['writer'].startswith('api:') if mode=='api' else result['writer']=='Qwen2.5-7B-Instruct-pengpai-lora-v2'
 (folder/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
 (folder/'article.md').write_text(result['final_text'])
 print('PASS',mode,'chars',len(result['final_text']),'draft_mode',result.get('draft_mode'),flush=True)
print('PASS: both real writer branches',flush=True)
