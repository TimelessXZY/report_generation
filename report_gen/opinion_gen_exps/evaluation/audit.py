"""Verify frozen results and report descriptive position/length diagnostics."""
import argparse
import collections
import hashlib
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(run):
    dest = ROOT / 'results' / run
    ev = dest / 'evaluation'
    manifest = json.loads((dest / 'manifest.json').read_text())
    freeze = json.loads((ev / 'generation_freeze.json').read_text())
    rows = read(dest / 'outputs.jsonl')
    packets = read(ev / 'packets.jsonl')
    judgments = read(ev / 'judgments.jsonl')
    mapping = json.loads((ev / 'mapping.private.json').read_text())
    expected = {(i, m) for i in manifest['ids'] for m in manifest['methods']}
    assert len(rows) == len(expected)
    assert {(r['id'], r['method']) for r in rows} == expected
    assert all(r['status'] == 'ok' and r['answer'].strip() for r in rows)
    assert sha(dest / 'outputs.jsonl') == freeze['outputs_sha256']
    assert sha(dest / 'manifest.json') == freeze['manifest_sha256']
    assert sha(ROOT / 'ArgGenBench/data/test.json') == manifest['data_sha256']
    assert all(sha(ROOT / p) == h for p, h in manifest['code_sha256'].items())
    assert len(judgments) == len(packets) == len(mapping) == len(rows) * 4
    pmap = {p['pair_id']: p for p in packets}
    jmap = {j['pair_id']: j for j in judgments}
    assert len(pmap) == len(packets) and len(jmap) == len(judgments)
    assert pmap.keys() == jmap.keys() == mapping.keys()
    groups = collections.defaultdict(dict)
    for pid, j in jmap.items():
        m = mapping[pid]
        assert j['dimension'] == m['dimension'] == pmap[pid]['dimension']
        assert j['winner'] in ('A', 'B', 'tie') and j['reason'].strip()
        result = 'tie' if j['winner'] == 'tie' else 'win' if j['winner'] == m['generated_label'] else 'lose'
        groups[(m['id'], m['method'], m['dimension'])][m['swap']] = result
    assert len(groups) == len(rows) * 2
    assert all(set(g) == {0, 1} for g in groups.values())
    inherited = json.loads((dest / 'inherited_outputs.json').read_text())
    parent = ROOT / 'results' / inherited['parent'] / 'outputs.jsonl'
    assert sha(parent) == inherited['sha256']
    assert (dest / 'outputs.jsonl').read_bytes().startswith(parent.read_bytes())
    old = read(ROOT / 'results/pilot_v4_first4/evaluation/judgments.jsonl')
    assert all(jmap[j['pair_id']] == j for j in old)
    # Grouped views must reconstruct the original packets exactly.
    batch_ids = []
    for path in sorted((ev / 'review_batches').glob('order*.json')):
        batch = json.loads(path.read_text())
        for comp in batch['comparisons']:
            packet = pmap[comp['pair_id']]
            assert batch['instruction'] == packet['instruction']
            assert comp['dimension'] == packet['dimension']
            for label in ('A', 'B'):
                assert batch['texts'][comp[label]] == packet['Answer ' + label]
            batch_ids.append(comp['pair_id'])
    assert len(set(batch_ids)) == len(batch_ids)
    assert set(batch_ids) == set(jmap) - {j['pair_id'] for j in old}
    agreement = {}
    for dim in ('IF', 'Quality'):
        selected = [g for (i, m, d), g in groups.items() if d == dim]
        same = sum(g[0] == g[1] for g in selected)
        opposite = sum({g[0], g[1]} == {'win', 'lose'} for g in selected)
        agreement[dim] = {'n': len(selected), 'same': same,
                          'agreement': same / len(selected), 'opposite': opposite}
    scored = read(dest / 'scored_outputs.jsonl')
    diagnostics = {}
    val = {'win': 1, 'tie': 0, 'lose': -1}
    for method in manifest['methods']:
        subset = [r for r in scored if r['method'] == method]
        raw = [val[r['IF']] + val[r['Quality']] for r in subset]
        diagnostics[method] = {
            'length_failures': sum(r['LF'] == 0 for r in subset),
            'non_losing_before_length_gate': sum(v >= 0 for v in raw),
            'non_losing_changed_to_loss_by_length': sum(
                r['LF'] == 0 and v >= 0 for r, v in zip(subset, raw)),
        }
    report = {
        'checked_local': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'outputs': len(rows), 'tasks': len(manifest['ids']), 'methods': len(manifest['methods']),
        'failures': 0, 'duplicates': 0, 'empty_outputs': 0,
        'all_expected_keys_present': True, 'frozen_code_unchanged': True,
        'inherited_outputs_unchanged': True, 'generation_freeze_hash_valid': True,
        'manifest_freeze_hash_valid': True, 'dataset_hash_valid': True,
        'first_four_judgments_unchanged': True, 'review_batches_lossless': True,
        'judge_packets': len(packets), 'judgments_complete': len(judgments),
        'judgments_pending': 0, 'each_output_has_four_judgments': True,
        'position_agreement': agreement, 'length_gate_diagnostics': diagnostics,
        'limitation': 'Same-assistant same-context order agreement, not independent inter-rater reliability.',
    }
    (ev / 'audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    audit(parser.parse_args().run)
