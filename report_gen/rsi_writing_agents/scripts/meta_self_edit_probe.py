"""A separate mechanism probe, not a claim of improved meta performance.

The main pilot permits meta edits but its first proposals left meta unchanged.
This probe explicitly seeds a meta-editing objective, checks an actual LLM
self-edit, then invokes that child policy for a second real LLM proposal.
No benchmark scores from this probe enter pilot_v2 selection.
"""
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rsi.api import Client
from rsi.core import digest, save
from rsi.meta import MetaAgent


def main():
    folder = ROOT / 'runs/meta_self_edit_probe'
    client = Client(folder, max_calls=6, max_tokens=100000)
    initial = json.loads((ROOT / 'configs/fixed_repair.json').read_text())
    # Human-designed initialization is explicit and archived, not disguised as
    # something learned in the main experimental arm.
    initial['meta']['instruction'] += (' 本次机制检验必须同时修改meta.instruction，'
        '让下一代采用更明确的失败归因、事实授权检查、候选去重和预算分配方法。'
        '不能只改变task，也不能仅改写措辞；需要可执行的提案步骤。'
        '基于反馈提出小范围修改，不扩大调用预算，不绕过固定评测。')
    feedback = [{'benchmark_id': 'mechanism_feedback', 'score': 0,
                 'diagnostics': {'observations': [
                     '此前允许meta自改的两次提案均保持meta不变，仅增加轮数或改task提示。',
                     '增加轮数未优于固定修订，补丁可在同模型复核接受后仍增加未授权事实。',
                     '应要求每项事实修补引用草稿原文，区别推论与既成事实，并先归因失败再选择改动。']}}]
    save(folder / 'initial.json', {'config': initial, 'feedback': feedback,
                                 'scope': 'mechanism only, manually strengthened initialization'})
    first_path = folder / 'first_proposal.json'
    if first_path.exists():
        first = json.loads(first_path.read_text())
    else:
        first = MetaAgent(client, initial['meta']).propose(initial, feedback, [], True)
        save(first_path, first)
    changed = digest(first['config']['meta']) != digest(initial['meta'])
    if not changed:
        save(folder / 'result.json', {'meta_changed': False, 'scope': 'failed mechanism probe'})
        raise RuntimeError('Meta stayed unchanged; no self-edit claimed')
    second_path = folder / 'second_proposal.json'
    if second_path.exists():
        second = json.loads(second_path.read_text())
    else:
        second = MetaAgent(client, first['config']['meta']).propose(first['config'], feedback,
                    [{'id': 'first', 'hypothesis': first['hypothesis']}], True)
        save(second_path, second)
    used = second['proposer_meta_hash'] == digest(first['config']['meta'])
    save(folder / 'result.json', {'meta_changed': changed, 'changed_meta_used_for_next_real_proposal': used,
         'initial_meta_hash': digest(initial['meta']), 'child_meta_hash': digest(first['config']['meta']),
         'second_proposer_meta_hash': second['proposer_meta_hash'],
         'scope': 'Operational configuration-level self-edit only; no performance/imp@k evidence'})
    print(json.dumps({'meta_changed': changed, 'changed_meta_used_for_next_real_proposal': used}))


if __name__ == '__main__':
    main()
