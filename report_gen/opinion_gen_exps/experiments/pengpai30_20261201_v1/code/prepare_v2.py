"""Experimental patch from static inspection and development observations only.
Production repository and native snapshot remain unchanged.
"""
import json,shutil,hashlib
from pathlib import Path
from common import ROOT,save,CFG
src=ROOT/'source/project/modules/agentic_report';dst=ROOT/'source/improved/modules/agentic_report'
if dst.exists():raise RuntimeError('v2 source already exists; no overwrite')
shutil.copytree(src,dst,ignore=shutil.ignore_patterns('__pycache__'))
p=dst/'roles.py';s=p.read_text();anchor='# 仅参与观点提出的专家角色'
pos=s.index(anchor)
override='''# Evidence-grounded specialization for Chinese public-policy opinion generation.
_DOMAIN_ROLES = {
 "regional_expert": ("制度与权利专家", "分析规则边界、责任归属、权利保障及公平；从材料中的具体规则出发，不套用区域国别或外部依赖叙事。"),
 "political_expert": ("执行与公共服务专家", "分析办理流程、部门协同、执行条件及服务可达性，明确谁采取什么行动。"),
 "economic_expert": ("成本与激励专家", "分析受影响者的成本、收益与激励条件；没有材料支持时不声称必然促进增长或提高效率。"),
 "security_expert": ("风险与问责专家", "分析材料揭示的具体风险、防范手段和监督责任，不强行引入地缘政治或社会不稳定判断。"),
 "social_culture_expert": ("公众体验与机会专家", "分析不同群体的实际体验、选择机会、教育与可及性；避免泛泛文化叙事。"),
}
for _r in AGENT_ROLES:
    if _r['id'] in _DOMAIN_ROLES:
        _name, _goal = _DOMAIN_ROLES[_r['id']]
        _r.update(name=_name, goal=_goal, worldview='以可核实材料为起点，允许在相关条件下推论，不预设支持或反对结论。', system_message='你是'+_name+'。'+_goal)

'''
s=s[:pos]+override+s[pos:];p.write_text(s)
p=dst/'workflow.py';s=p.read_text().replace('clusters_dict.get(cid, [])[:2]','clusters_dict.get(cid, [])[:6]');p.write_text(s)
p=dst/'persona.py';s=p.read_text().replace('(evidence_preview or "").strip()[:1500]','(evidence_preview or "").strip()[:6000]')
s=s.replace('n_cap = max(1, min(len(PROPOSING_ROLES), (n_paragraphs + 2) // 3))','n_cap = max(1, min(3, len(PROPOSING_ROLES), (n_paragraphs + 1) // 2))')
s=s.replace('必须符合该角色的世界观偏见；','只依据材料，给出可论证且范围明确的议题视角，不预设结论；')
p.write_text(s)
p=dst/'debate.py';s=p.read_text().replace('existing_titles = [c.title for c in claims]','existing_titles = [c.title + "：" + c.explanation for c in claims]')
s=s.replace('为区域国别社论报告提出观点','围绕当前公共议题提出互补观点')
s=s.replace('观点解释，必须基于证据，不要过度推断（50-150字）','观点解释（50-150字）：用具体材料解释为什么主张成立，再说明真正影响结论的条件；禁止只抄条文或只罗列措施')
s=s.replace('self._revise(query, current_claims, challenge_texts, round_id)','self._revise(query, current_claims, challenge_texts, round_id, paragraphs=paragraphs)')
start=s.index('    def _revise(');before=s[:start];tail=s[start:]
tail=tail.replace('        round_id: int,\n','        round_id: int,\n        paragraphs: Optional[List[Dict[str, Any]]] = None,\n',1)
tail=tail.replace('反方质询：\n{challenges_text}', '原始证据（质询不是事实，不得仅因质询凭空添加条件）：\n{_format_paragraphs(paragraphs or [])}\n\n反方质询：\n{challenges_text}')
tail=tail.replace('"revised_confidence": 0.0','"revised_confidence": 0.0,\n      "revised_title": "与修订解释一致的标题，10-20字",\n      "evidence_ids": ["修订内容实际对应的证据ID"]')
tail=tail.replace('claim_by_id[cid].confidence = new_conf','claim_by_id[cid].confidence = new_conf\n                        new_title = str(rev.get("revised_title", "")).strip()\n                        if new_title: claim_by_id[cid].title = new_title\n                        new_ids = rev.get("evidence_ids", [])\n                        if isinstance(new_ids, list) and new_ids:\n                            claim_by_id[cid].evidence_refs = _resolve_evidence_refs([str(x) for x in new_ids], _build_para_map(paragraphs or []))')
s=before+tail;p.write_text(s)
p=dst/'payoff.py';s=p.read_text();a=s.index('    total = (');b=s.index('    return round(total, 4)',a)
s=s[:a]+'    total = 0.85 * fact_score + 0.15 * evidence_coverage\n'+s[b:]
s=s.replace('        fact = v.score if v else 0.0','        fact = v.score if v else 0.0\n        if not c.evidence_refs:\n            hard_drop += 1\n            continue')
p.write_text(s)
spec={'name':'Ours_v2','changes':['public-policy role specialization without directional worldview bias','persona preview includes all provided paragraphs','up to 3 complementary roles for 4-6 paragraphs','later experts see previous full claims','revision sees original evidence and can align title/citations','payoff 85% internal evidence/reasoning + 15% reference coverage; no self-confidence/stance/role bonus','no reference => excluded'],'selection':'native threshold, lexical dedup and role-aware top4 retained','development_ids':CFG['dev_ids'],'test_ids':CFG['test_ids'],'test_scores_used_for_design':False,'code_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in dst.glob('*.py')}}
save(ROOT/'config/improved_v2.json',spec)
print('v2 snapshot prepared')
