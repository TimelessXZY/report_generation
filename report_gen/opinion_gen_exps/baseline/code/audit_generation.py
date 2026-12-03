"""Audit selection and call count without reading external quality rankings."""
from pathlib import Path
import json,re,hashlib
BASE=Path(__file__).resolve().parents[1]
def main():
 checks=[]
 for root in sorted((BASE/'runs').glob('natural_r*')):
  for method in ['P1','P2','P3','P4']:
   for f in (root/'generation'/method).glob('*.json'):
    g=json.loads(f.read_text());record={'run':root.name,'method':method,'id':g['id'],'status':g['status']}
    if g['status']!='ok':record['error']=g.get('error');checks.append(record);continue
    details=g['algorithm_trace'];calls=g['cost']['calls'];repair=int('format_repair' in g)
    if method in ['P1','P2','P3']:
     candidates=[x['raw'] for x in details['calls'] if '<winner>' not in x['prompt']]
     if method!='P1':candidates=details['snapshots'][-1]
     record['selected_exact_candidate']=g['raw_final'] in candidates
     record['expected_calls']=6+repair if method=='P1' else 16+repair
     record['winner_fallback']=details['winner_fallback']
     if method!='P1':record['three_snapshots_of_five']=len(details['snapshots'])==3 and all(len(x)==5 for x in details['snapshots'])
    else:record['expected_calls']=9+4*len(details['plan'])+repair+sum(x['stage'].endswith('_cardinality_repair') for x in details['stages'])
    record['actual_calls']=calls;record['calls_match']=calls==record['expected_calls']
    checks.append(record)
 out=BASE/'config/generation_mechanism_audit.json';out.write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({'outputs_checked':len(checks),'mechanical_violations':[x for x in checks if x.get('calls_match') is False or x.get('selected_exact_candidate') is False or x.get('three_snapshots_of_five') is False]},ensure_ascii=False))
if __name__=='__main__':main()
