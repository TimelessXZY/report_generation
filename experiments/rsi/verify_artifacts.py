"""Verify lineage, frozen code/data, blinded proposer input, and recorded decisions."""
import json
import sys
from pathlib import Path
from .core import StrategyStore, digest, gate
from .fixtures import DEVELOPMENT, VALIDATION, TEST
from .runner import EVALUATOR_PROMPT


def verify(directory):
    p=Path(directory)
    read=lambda name:json.loads((p/name).read_text())
    m=read('manifest.json');s=read('summary.json')
    assert m['dataset_hash']==digest([DEVELOPMENT,VALIDATION,TEST])
    assert m['evaluator_hash']==digest(EVALUATOR_PROMPT)
    for path,expected in m['source_hashes'].items():assert digest(Path(path).read_text())==expected,path
    champion=s['baseline'];val=read('baseline_validation.json')
    for h in s['history']:
        i=h['iteration'];inp=read(f'round{i}_proposer_input.json')
        assert {x['task']['id'] for x in inp['development_feedback']}=={c['id'] for c in DEVELOPMENT}
        visible=json.dumps(inp,ensure_ascii=False)
        for c in VALIDATION+TEST:
            assert c['id'] not in visible and c['evidence'][0]['text'] not in visible
        assert h['parent']==champion
        if 'decision' not in h:continue
        candidate=read(f'round{i}_validation.json')
        expected=gate(val,candidate)
        assert expected==h['decision'],f'gate mismatch round {i}'
        if expected['accepted']:champion=h['candidate'];val=candidate
    assert champion==s['final']==read('frozen_strategy.json')['id']
    assert StrategyStore(p/'versions.sqlite3').champion()==champion
    assert {r['case_id'] for r in read('final_test.json')}=={c['id'] for c in TEST}
    calls=[json.loads(line) for line in (p/'calls.jsonl').read_text().splitlines()]
    assert len(calls)==s['total_api_calls'] and len({r['call_id'] for r in calls})==len(calls)
    result=dict(source_and_data_hashes=True,proposer_split_isolation=True,gate_recomputed=True,
                lineage_and_frozen_version=True,calls=len(calls),call_errors=sum('error' in r for r in calls),
                total_tokens=sum(r.get('tokens',0) for r in calls))
    (p/'artifact_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    return result
if __name__=='__main__':print(json.dumps(verify(sys.argv[1]),ensure_ascii=False))
