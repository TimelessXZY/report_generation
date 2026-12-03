"""Offline provenance, cutoff, leakage and real project reference-resolution checks."""
import hashlib,inspect,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];E=ROOT/'evidence_v1'
def readl(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def main():
 project=Path('/home/admin2024/repos/xzy_ReportGenerate');sys.path.insert(0,str(project))
 from modules.agentic_report.workflow import _cluster_paragraphs,run_agentic_report_game
 from modules.agentic_report.debate import _build_para_map,_resolve_evidence_refs,_format_paragraphs
 from modules.agentic_report.rag_context import build_role_context
 inputs=readl(E/'data/inputs.jsonl'); native=readl(E/'data/native_inputs.jsonl');gold=readl(E/'data/gold.jsonl');original={r['id']:r for r in readl(ROOT/'data/gold.jsonl')}
 prov=readl(E/'data/provenance.jsonl'); ledger=readl(E/'data/screening_100.jsonl'); pp={r['evidence_id']:r for r in prov}
 assert len(inputs)==len(native)==len(gold)==30;assert len(ledger)==100
 assert len({r['id'] for r in ledger})==100
 assert sum(r['decision']=='keep' for r in ledger)==30
 source_cache={}; checked=0
 for row,n,g in zip(inputs,native,gold):
  assert row['id']==n['id']==g['id']
  assert g['claims']==original[g['id']]['claims'] # original references retained verbatim
  payload=n['native_input'];inspect.signature(run_agentic_report_game).bind(**payload,llm=object())
  paras=_cluster_paragraphs(payload['cluster_results'],'topic'); assert paras==row['evidence']
  assert 3<=len(paras)<=6 and all(0<len(p['text'])<=400 for p in paras)
  refs=_resolve_evidence_refs([p['id'] for p in paras],_build_para_map(paras))
  assert [e.text for e in refs]==[p['text'] for p in paras] # no 400-char truncation
  assert [e.article_id for e in refs]==[p['article_id'] for p in paras]
  assert all('['+p['id']+']' in _format_paragraphs(paras) for p in paras)
  ctx=build_role_context(payload['query'],payload['cluster_results']['clusters'],[],[{'id':'check'}]);assert ctx['check']==paras
  model_blob=json.dumps(payload,ensure_ascii=False)
  assert not any(k in model_blob for k in ['evidence_spans','claim_support_context','annotation_provenance','content_sha256'])
  assert g['source']['url'] not in model_blob
  for c in g['claims']:assert c['claim'] not in model_blob
  for p in paras:
   assert row['baseline_prompt'].count(p['text'])==1
   pr=pp[p['id']];sid=pr['source_id'];s=source_cache.setdefault(sid,json.loads((E/'sources'/f'{sid}.json').read_text()))
   assert s['status']=='fetched';assert hashlib.sha256((E/'sources'/f'{sid}.html').read_bytes()).hexdigest()==pr['html_sha256']
   ls=s['text'].splitlines();sel=[ls[i] for i in pr['line_ids']]
   assert hashlib.sha256('\n'.join(sel).encode()).hexdigest()==pr['selected_source_text_sha256']
   if pr['mode']=='official_text_excerpt':assert p['text'].endswith(''.join(sel))
   assert p['published_at'][:10]<=row['scenario_date'];assert p['article_id']!=g['source']['contId']
   checked+=1
  assert {e for m in g['claim_support_context'] for e in m['evidence_ids']}<={p['id'] for p in paras}
 report={'status':'passed','questions':30,'paragraphs_checked':checked,'screening_rows':100,'checks':['source snapshot SHA256','source line selection SHA256','reference claims unchanged','no gold fields/editorial URL/reference claims in native input','baseline/native evidence identical','real workflow signature bind','real project cluster selection','real EvidenceRef resolution without text truncation','real role context construction','day-level source cutoff'],'not_tested':['LLM generation quality','end-to-end paid model calls','independent human fact verification','minute-level availability for date-only pages'],'project_code_hashes':{n:hashlib.sha256((project/'modules/agentic_report'/n).read_bytes()).hexdigest() for n in ['workflow.py','debate.py','models.py','rag_context.py']}}
 (E/'reports/validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
