"""Assemble frozen assistant annotations; validate provenance without an LLM/API."""
import json, hashlib, itertools, re
from collections import Counter
from pathlib import Path
if __package__:
 from .build import ROOT, prepare, sha, write
else:
 from build import ROOT, prepare, sha, write

FORMAT = {'opinions': [{'perspective': '视角名称', 'claim': '一个明确观点', 'reasoning': '支持该观点的理由'}]}
TASK = '''请围绕下面的背景和问题，提出3—5条有区别、不重复的观点。每条包含视角名称、一个明确主张和简短理由。不要只更换角色名称来重复同一观点；无需强行安排正反对立。依据给定情境讨论，不编造具体数字、案例或已发生的政策效果。只输出JSON，格式为：{"opinions":[{"perspective":"...","claim":"...","reasoning":"..."}]}。'''

def jsonl(path, rows):
 path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))

def bigrams(s):
 s=re.sub(r'[^\u4e00-\u9fffA-Za-z0-9]','',s)
 return set(zip(s,s[1:]))

def main():
 prepare()
 articles=json.loads((ROOT/'data/sampled_articles.json').read_text())
 anns=[json.loads(p.read_text()) for p in sorted((ROOT/'annotations').glob('PP-OP-*.json'))]
 assert len(articles)==len(anns)==100
 assert len({a['question'] for a in anns})==100
 assert len({a['contId'] for a in articles})==100
 inputs=[];golds=[];combined=[];md=['# 澎湃社论多视角观点生成：100题（v0.1）','',
 '审阅版，包含答案，请勿作为生成模型输入。参考观点代表原文作者论证，不是唯一正确答案，也不等于核实过的事实。',
 '模型统一输出3—5条观点，每条包含 perspective、claim、reasoning。以下标题和原文证据只在答案侧出现。','']
 span_count=0
 for r,a in zip(articles,anns):
  assert a['id']==r['benchmark_id']
  assert sha(r['content'])==r['content_sha256']
  assert 3<=len(a['claims'])<=5
  assert len({c['claim'] for c in a['claims']})==len(a['claims'])
  assert len({c['perspective'] for c in a['claims']})==len(a['claims'])
  for c in a['claims']:
   assert c['evidence_spans']
   for s in c['evidence_spans']:
    assert r['content'][s['start']:s['end']]==s['text']
    assert r['sentences'][s['sid']]==s
    span_count+=1
  bg_spans=[r['sentences'][i] for i in a['background_source_sids']]
  assert bg_spans
  instruction=f"{TASK}\n\n情境时间：{r['pubTime'][:10]}（按该时间背景讨论，背景中的事件为资料记载，未经独立事实核验。）\n背景：{a['background']}\n问题：{a['question']}"
  # Gold/title/full-text/URL are never serialized to generation input.
  inp={'id':a['id'],'scenario_date':r['pubTime'][:10],'background':a['background'],'question':a['question'],'instruction':instruction}
  assert all(k not in inp for k in ['claims','title','content','url','evidence_spans'])
  flags=['assistant_annotated_not_independently_human_verified','source_facts_not_independently_verified','single_source_nonexhaustive_reference']
  if not r['title'].startswith('【社论】'):flags.append('editorial_column_nonstandard_title')
  gold={'id':a['id'],'source':{k:r[k] for k in ['contId','url','title','pubTime','nodeName','source_line','content_sha256']},'background_evidence_spans':bg_spans,'claims':a['claims'],'annotation_provenance':a['annotation_provenance'],'quality_flags':flags}
  inputs.append(inp);golds.append(gold);combined.append({'id':a['id'],'input':inp,'gold':gold})
  md.extend([f"## {a['id']}｜{a['question']}",'',f"**情境时间**：{r['pubTime'][:10]}",f"**背景**：{a['background']}",'',f"**出处**：[{r['title']}]({r['url']})（原始JSONL第{r['source_line']}行）",'', '**参考论点及证据**：',''])
  for c in a['claims']:
   md.extend([f"- **{c['claim_id']}｜{c['perspective']}**：{c['claim']}"])
   # No shortened or fabricated excerpts.
   for s in c['evidence_spans']:
    md.append(f"  - 原文 S{s['sid']}，字符[{s['start']},{s['end']})：{s['text'].strip()}")
  md.append('')
 jsonl(ROOT/'data/inputs.jsonl',inputs);jsonl(ROOT/'data/gold.jsonl',golds)
 jsonl(ROOT/'data/benchmark.jsonl',combined)
 (ROOT/'docs/100题_题面与原文论点.md').write_text('\n'.join(md)+'\n')
 pairs=[]
 for i,j in itertools.combinations(range(100),2):
  x=bigrams(inputs[i]['question']+inputs[i]['background']);y=bigrams(inputs[j]['question']+inputs[j]['background'])
  sim=len(x&y)/len(x|y)
  pairs.append({'id_a':inputs[i]['id'],'id_b':inputs[j]['id'],'jaccard':round(sim,4),'question_a':inputs[i]['question'],'question_b':inputs[j]['question']})
 pairs.sort(key=lambda p:p['jaccard'],reverse=True)
 write(ROOT/'reports/topic_similarity_review.json',{'method':'Chinese character bigram Jaccard on question+background; lexical diagnostic only, not semantic deduplication','top_30_pairs':pairs[:30],'manually_identified_related_groups':[['PP-OP-005','PP-OP-085'],['PP-OP-021','PP-OP-096'],['PP-OP-065','PP-OP-079'],['PP-OP-066','PP-OP-089'],['PP-OP-086','PP-OP-095'],['PP-OP-074','PP-OP-090'],['PP-OP-057','PP-OP-083'],['PP-OP-047','PP-OP-051','PP-OP-100']],'split_status':'No train/test split assigned. Groups are illustrative, not exhaustive; cluster and review before splitting.'})
 report={'status':'passed_structural_checks_not_semantic_certification','items':len(inputs),'reference_claims':sum(len(g['claims']) for g in golds),'evidence_spans':span_count,'claims_per_item':dict(sorted(Counter(len(g['claims']) for g in golds).items())),'date_min':min(i['scenario_date'] for i in inputs),'date_max':max(i['scenario_date'] for i in inputs),'article_year_counts':dict(sorted(Counter(i['scenario_date'][:4] for i in inputs).items())),'nonstandard_title_items':[g['id'] for g in golds if 'editorial_column_nonstandard_title' in g['quality_flags']],'checks':['reproducible frozen sample','100 unique article IDs and questions','3 to 5 distinct claim strings/perspective labels per item','source text SHA256','all evidence exact substrings with Python Unicode offsets [start,end)','sentence record correspondence','valid background source sentence IDs','input schema excludes gold/title/full text/URL'],'not_verified':['independent human semantic agreement','factual/legal accuracy of source','exhaustive argument coverage','semantic redundancy and leakage fully eliminated','model evaluation performance']}
 write(ROOT/'reports/validation_report.json',report)
 write(ROOT/'data/metadata.json',{'name':'Pengpai-Opinion-100','version':'0.1','created':'2026-11-27','language':'zh-CN','status':'assistant-annotated research prototype','items':100,'sampling_seed':20261127,'output_schema':FORMAT,'reference_type':'single-editorial author arguments with exact source evidence; nonexhaustive','generation_sees_full_article':False,'split':'unsplit','source_rights':'source articles retain original rights; no redistribution license granted by this project'})
 print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
