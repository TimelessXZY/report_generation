from __future__ import annotations

import copy
import json

from .core import digest
from .task import INTERNAL_MODEL, validate_config


class MetaAgent:
    def __init__(self, client, policy):
        self.client, self.policy = client, policy

    def propose(self, parent, feedback, archive, evolve_meta=True):
        # No references, no holdout, and no evaluation/data/budget modifications.
        failures = sorted(feedback, key=lambda r: r['score'])[:self.policy['feedback_limit']]
        prompt = self.policy['instruction'] + '\n' + '''你改进的是“冻结LoRA v2原始生成+Qwen72B局部编辑+固定复核”的写作harness。
输出严格JSON：{"hypothesis":"改动机制和预期取舍","config":{"task":{"audit_instruction":"完整中文核查编辑指令","max_edit_ratio":0.35,"max_patches":10,"rounds":1,"verify":true},"meta":{"instruction":"下一代改进器的完整策略，后续真的执行","feedback_limit":4}}}。
只允许修改以上配置；不能修改写作模型、评测器、评分标准、切分、预算或数据。max_edit_ratio在(0,0.5]，max_patches在1..16，rounds在1..2且verify必须为true。meta.feedback_limit在1..6。
修改需要针对可观察失败；若拒绝率高，改善补丁预算/核查而非绕过验证。推理不是外部事实，不能一律删除。不要背诵题目或生成题目专属策略。维持文章篇章结构与语言力度。
'''
        prompt += '\n是否允许修改meta：' + str(evolve_meta)
        prompt += '\n' + json.dumps({'parent': parent, 'failures': failures, 'archive': archive}, ensure_ascii=False)
        obj = self.client.object('meta_proposal', INTERNAL_MODEL, prompt, max_tokens=4096)
        proposed = copy.deepcopy(obj['config'])
        # The frozen-meta arm may omit the non-editable field; inherit it before
        # interface validation. All other unknown or missing fields still fail.
        if not evolve_meta and 'meta' not in proposed:
            proposed['meta'] = copy.deepcopy(self.policy)
        child = validate_config(proposed)
        if not evolve_meta:
            child['meta'] = copy.deepcopy(self.policy)
        return {'config': child, 'hypothesis': obj['hypothesis'],
                'proposer_meta_hash': digest(self.policy), 'evolve_meta': evolve_meta}
