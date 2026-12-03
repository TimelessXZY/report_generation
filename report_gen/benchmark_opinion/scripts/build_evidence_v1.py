"""Build frozen evidence inputs, provenance, reference subset and 100-item ledger (offline)."""
import csv,hashlib,html,json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; E=ROOT/'evidence_v1'
def readl(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def dumpl(p,rows):p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 inp={r['id']:r for r in readl(ROOT/'data/inputs.jsonl')}; gold={r['id']:r for r in readl(ROOT/'data/gold.jsonl')}
 cur=json.loads((E/'annotations/curated_packets.json').read_text()); rejected=json.loads((E/'annotations/rejected_reasons.json').read_text())
 audit={r['id']:r for r in json.loads((E/'reports/editorial_audit.json').read_text())}; urls=json.loads((E/'annotations/candidate_urls.json').read_text())
 assert len(cur)+len(rejected)==100
 packets=[]; native=[]; provenance=[]; refs=[]; manifest={}; screening=[]
 for r in cur:
  q=inp[r['id']]; paras=[]; ss={}
  for sid,meta in r['sources'].items():
   s=json.loads((E/'sources'/f'{sid}.json').read_text()); assert s['status']=='fetched',sid
   assert sha((E/'sources'/f'{sid}.html').read_bytes())==s['sha256']
   # Publication time is kept separate from original event/public-availability time.
   ss[sid]={k:s.get(k) for k in ['source_id','title','requested_url','final_url','fetched_at','sha256','http_status']};ss[sid].update(meta)
   assert meta['published_at'][:10]<=q['scenario_date']
   manifest[sid]=ss[sid]
  for i,g in enumerate(r['groups'],1):
   sid=g.get('source_id',r['primary_source_id']); s=json.loads((E/'sources'/f'{sid}.json').read_text()); lines=s['text'].splitlines()
   selected=[lines[j] for j in g['lines']]; body=g.get('text') or ''.join(selected)
   assert len(body)<=380,(r['id'],i,len(body))
   # Actual text seen by all methods. Provenance and gold remain outside this text.
   text=f'（资料日期：{ss[sid]["published_at"][:10]}）'+body
   pid=f'{r["id"]}-E{i:02d}'
   p={'id':pid,'content_id':pid,'article_id':sid,'text':text,'score':1.0,'source_url':s['requested_url'],'published_at':ss[sid]['published_at']}
   paras.append(p)
   provenance.append({'id':r['id'],'evidence_id':pid,'source_id':sid,'source_url':s['requested_url'],'source_snapshot':f'sources/{sid}.json','html_sha256':s['sha256'],'line_ids':g['lines'],'selected_source_text_sha256':sha('\n'.join(selected).encode()),'mode':g['mode'],'text':text,'reviewer':r['reviewer']})
  assert 3<=len(paras)<=6
  assert len(r['claim_to_groups'])==len(gold[r['id']]['claims']),r['id']
  question=q['question']; query=f'情境日期：{q["scenario_date"]}。问题：{question}\n请基于给定材料提出有区别、可论证的观点，力争3—4条；证据不足可少提。区分事实、政策规定与推论，不编造数据、案例或实施成效；每条观点引用材料ID。'
  payload={'query':query,'report_style':'shelun','cluster_results':{'clusters':{'topic':paras}},'retrieved_articles':[]}
  baseline=query+'\n\n材料：\n'+'\n\n'.join(f'[{p["id"]}] {p["text"]}' for p in paras)+'\n\n只输出JSON：{"opinions":[{"claim":"明确主张","reasoning":"理由","evidence_ids":["材料ID"]}]}。'
  native.append({'id':r['id'],'native_input':payload})
  packets.append({'id':r['id'],'scenario_date':q['scenario_date'],'question':question,'evidence':paras,'sources':list(ss.values()),'baseline_prompt':baseline,'collection_version':'evidence_v1'})
  original=gold[r['id']]
  refs.append({**original,'evidence_version':'evidence_v1','claim_support_context':[{'claim_id':c['claim_id'],'evidence_ids':[paras[k-1]['id'] for k in ix],'relation':'factual_context_for_argument_not_entailment','note':'支持讨论该论点的事实背景，不表示来源直接证明作者的规范性主张或因果效果。'} for c,ix in zip(original['claims'],r['claim_to_groups'])],'evidence_review_note':r['review_note']})
 kept={r['id']:r for r in cur}
 for id,q in inp.items():
  n=int(id[-3:]);r=kept.get(id);candidate_urls=urls.get(str(n),[])
  candidate_states=[]
  for u in candidate_urls:
   sid=sha(u.encode())[:16];p=E/'sources'/f'{sid}.json';s=json.loads(p.read_text()) if p.exists() else {}
   candidate_states.append({'url':u,'source_id':sid,'fetch_status':s.get('status','not_fetched')})
  screening.append({'id':id,'question':q['question'],'scenario_date':q['scenario_date'],'editorial_url':gold[id]['source']['url'],'local_editorial_found':audit[id]['local_found'],'editorial_online_status':audit[id]['online_status'],'search_file':f'search/batch_{((n-1)//4)*4}.json','decision':'keep' if r else 'reject','reason':'正文已读，提供可追溯事件或规则及至少三个可讨论方面；参考意见仍属作者立场。' if r else rejected[str(n)],'source_ids':list(r['sources']) if r else [],'candidate_sources':candidate_states,'review_note':r['review_note'] if r else '', 'rejection_scope':'本轮未达到入库条件，不代表互联网不存在可用证据。' if not r else ''})
 dumpl(E/'data/inputs.jsonl',packets);dumpl(E/'data/native_inputs.jsonl',native);dumpl(E/'data/gold.jsonl',refs);dumpl(E/'data/provenance.jsonl',provenance);dumpl(E/'data/screening_100.jsonl',screening);dump(E/'data/source_manifest.json',list(manifest.values()))
 with (E/'reports/screening_100.csv').open('w',encoding='utf-8-sig',newline='') as f:
  fields=['id','scenario_date','question','decision','reason','review_note','editorial_url','search_file']; w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(screening)
 stats={'screened':len(screening),'retained':len(cur),'rejected':len(rejected),'reference_claims':sum(len(r['claims']) for r in refs),'used_sources':len(manifest),'evidence_paragraphs':len(provenance),'min_input_characters':min(sum(len(p['text']) for p in r['evidence']) for r in packets),'median_input_characters':statistics.median(sum(len(p['text']) for p in r['evidence']) for r in packets),'max_input_characters':max(sum(len(p['text']) for p in r['evidence']) for r in packets),'max_paragraph_characters':max(len(p['text']) for r in packets for p in r['evidence']),'model_runs':0,'review_status':'assistant reviewed; independent human review pending'}
 dump(E/'reports/build_summary.json',stats)
 # Review-only viewer; baseline/native inputs are separate files without reference answers.
 esc=lambda x:html.escape(str(x)); rows=[]
 for r,g in zip(packets,refs):
  facts=''.join(f'<p><b>{esc(p["id"])}</b> {esc(p["text"])} <a target="_blank" rel="noreferrer" href="{esc(p["source_url"])}">原始来源</a></p>' for p in r['evidence'])
  claims=''.join(f'<li>{esc(c["claim"])}<small>讨论背景：{esc(", ".join(m["evidence_ids"]))}</small></li>' for c,m in zip(g['claims'],g['claim_support_context']))
  rows.append(f'<tr><td>{esc(r["id"])}<br><small>{esc(r["scenario_date"])}</small></td><td><b>{esc(r["question"])}</b><details><summary>完整 baseline 输入</summary><pre>{esc(r["baseline_prompt"])}</pre></details></td><td>{facts}</td><td><ol>{claims}</ol><p class="note">{esc(g["evidence_review_note"])}</p><a href="{esc(g["source"]["url"])}" target="_blank">参考论点所在社论</a></td></tr>')
 page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>澎湃观点题库：事实素材版30题</title><style>body{font:16px/1.7 system-ui;margin:25px;color:#203040;background:#f8fafc}table{border-collapse:collapse;background:white;width:100%}td,th{border:1px solid #d8e0e8;padding:14px;vertical-align:top}th{background:#e9f1fa;position:sticky;top:0}td:first-child{width:8%}td:nth-child(2){width:19%}td:nth-child(3){width:43%}td:last-child{width:30%}small{display:block;color:#627286}.note{color:#865f16}pre{white-space:pre-wrap;font-size:13px}a{color:#176bb1}input{padding:10px;width:50%;margin:12px 0}p{margin:0 0 12px}summary{cursor:pointer;color:#176bb1}</style><h1>事实素材版：30题</h1><p>已筛查原100题，保留30题。第三列是生成输入；第四列是仅供评测的社论参考意见，不能传给生成模型。材料按社论日期筛选；政策目标不等于已实现效果。</p><p>评估仍分多样性统计与六维0—5分Rubric。参考观点不是唯一正确答案；引用支持度应回查输入事实。详见 <a href="../观点生成评估方案与Rubric_v2.md">评估方案</a>、<a href="README.md">素材说明</a>、<a href="reports/screening_100.csv">100题筛选表</a>。</p><input id="filter" placeholder="搜索题号、问题或材料关键词"><span id="count">30题</span><table><thead><tr><th>题号/日期</th><th>题面</th><th>事实材料（输入）</th><th>社论参考观点与边界（评测专用）</th></tr></thead><tbody>'''+''.join(rows)+'''</tbody></table><script>document.querySelector('#filter').oninput=function(){let n=0;for(let r of document.querySelectorAll('tbody tr')){r.hidden=!r.textContent.toLowerCase().includes(this.value.toLowerCase());if(!r.hidden)n++}document.querySelector('#count').textContent=n+'题'}</script></html>'''
 (E/'index.html').write_text(page)
 print(json.dumps(stats,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
