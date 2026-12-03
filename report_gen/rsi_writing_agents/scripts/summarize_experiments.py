"""Build an auditable Markdown readout from recorded artifacts (no API calls)."""
import json
import sys
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rsi.api import committed_tokens
from rsi.core import read_jsonl, save


def load(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def main():
    run = ROOT / 'runs/pilot_v2'
    lines = ['# 小规模实验结果', '',
             '日期：2026-10-17。由保存的JSON自动汇总；方法、人工式抽查和失败过程见 method.md、manual_review.md、experiment_log.md。', '',
             '**结论边界：不同裁判不能直接对标历史87.70/93.00。已发现修订新增未授权事实且同模型复核/评分漏检，任何高分都不能单独作为达到目标或可部署的证据。**', '',
             '## 开发集：同题同主评（Qwen2.5-72B，n=6）', '',
             '| 候选 | 均分 | 说明 |', '|---|---:|---|']
    final = load(run / 'result.json')
    if final:
        h = final['holdout']
        selected_name = final['selected']
        lines[4:4] = [f'**本轮未验证成功。** 主评保留集n=10：冻结策略{h[selected_name]["mean"]:.2f}、原LoRA{h["lora"]["mean"]:.2f}、静态GPT输出{h["gpt_output"]["mean"]:.2f}。自动搜索未超过固定修订；唯一胜题的事实维度下降，不建议部署。', '']
    names = [('baseline_lora', '冻结的历史LoRA输出'), ('historical_gpt_output', '只读取静态历史输出，不请求GPT服务'),
             ('fixed_repair', '一轮固定局部修订'), ('hyper_1', '允许meta修改，实际meta未变'),
             ('hyper_2', '允许meta修改，实际meta未变'), ('fixed_meta_1', '固定meta，两次提案中的第一次'),
             ('fixed_meta_2', '固定meta，两次提案中的第二次')]
    for name, description in names:
        result = load(run / name / 'dev/summary.json')
        if result:
            lines.append(f'| {name} | {result["mean"]:.2f} | {description} |')
    lines += ['', '完整档案和父子谱系：`runs/pilot_v2/archive.json`。自动搜索各分支从档案选优；如果子代较差，允许保留共同起点fixed_repair。', '',
              '## 冻结与保留测试', '']
    frozen = load(run / 'frozen_candidate.json')
    if frozen:
        lines += [f'在读取holdout前冻结：`{frozen["id"]}`。验证集候选均分：`{json.dumps(frozen["validation"], ensure_ascii=False)}`。', '']
    primary = load(run / 'result.json')
    if primary:
        lines += ['主评Qwen72B，内部holdout n=10：', '', '| 系统 | 均分 | D1覆盖 | D2事实 | D5论证 | D6语体 |', '|---|---:|---:|---:|---:|---:|']
        for name, result in primary['holdout'].items():
            d = result['dimensions']
            lines.append(f'| {name} | {result["mean"]:.2f} | {d["D1_content_coverage"]:.2f} | {d["D2_factual_grounding"]:.2f} | {d["D5_reasoning_and_evidence"]:.2f} | {d["D6_pengpai_register"]:.2f} |')
        for key, label in [('paired_vs_lora', '相对LoRA'), ('paired_vs_gpt_output', '相对静态GPT输出')]:
            p = primary[key]
            lines += ['', f'{label}：差值{p["delta"]:+.2f}分，题目配对bootstrap 95%区间{p["bootstrap_95"]}；胜/平/负={p["wins"]}/{p["ties"]}/{p["losses"]}。']
        lines += ['', '该区间只反映题目抽样，不包含生成/裁判随机性。主评与编辑同模型，存在自偏好；原benchmark也已多次被使用，故这里只是内部holdout。', '']
    else:
        lines += ['尚无完整保留集结果，不报告部分均分。', '']
    secondary = load(run / 'secondary_judge/summary.json')
    if secondary:
        lines += ['## 异模型复评：DeepSeek-V3.2', '', '| 系统 | 同一holdout均分 |', '|---|---:|']
        for name, result in secondary['summary'].items():
            lines.append(f'| {name} | {result["mean"]:.2f} |')
        lines += ['', f'相对LoRA配对差：`{json.dumps(secondary["paired_vs_lora"], ensure_ascii=False)}`。',
                  '', '此裁判在开发阶段出现明显天花板，复评用于暴露结论是否依赖单裁判，不应将其高分解释为历史93分口径。', '']
    lines += ['## 实际meta自修改', '']
    probe = load(ROOT / 'runs/meta_self_edit_probe/result.json')
    if probe:
        lines += [f'独立机制探针：meta_changed={probe["meta_changed"]}，改后meta用于下一次真实提案={probe.get("changed_meta_used_for_next_real_proposal", False)}。',
                  '', '该探针使用明确记录的人工增强初始化，只证明配置自修改与执行链可运行，没有任务收益或imp@k结论。主实验两代meta均未改变，不能宣称其已通过递归改进提升性能。', '']
    lines += ['## 全新本地推理', '']
    fresh = load(ROOT / 'runs/local_bf16_cpu_smoke/summary.json')
    if fresh:
        lines += [f'BF16、CPU、greedy，预先固定的两题均分{fresh["mean"]:.2f}（n=2）。这是独立推理条件，不替代历史采样基线。', '']
        generations = read_jsonl(ROOT / 'runs/local_bf16_cpu_smoke/generations.jsonl')
        for r in generations:
            lines.append(f'- {r["benchmark_id"]}：{r["inference"]["completion_tokens"]}输出tokens，{r["inference"]["seconds"]:.1f}秒。')
    transfer = load(ROOT / 'runs/local_bf16_cpu_smoke/transfer_summary.json')
    if transfer:
        lines += ['', f'冻结策略迁移至上述两篇全新输出：修前{transfer["before"]["mean"]:.2f}，修后{transfer["after"]["mean"]:.2f}。n=2且题目属于dev，不能作为泛化证明。', '']
    ledgers = [read_jsonl(p) for p in (ROOT / 'runs').glob('*/api_ledger.jsonl')]
    events = [e for ledger in ledgers for e in ledger]
    counts = Counter(e['event'] for e in events)
    actual = sum(e.get('usage', {}).get('total_tokens', 0) for e in events)
    role_stats = defaultdict(lambda: Counter())
    role_latency = defaultdict(list)
    for ledger in ledgers:
        reservations = {e['call_id']: e for e in ledger if e['event'] == 'reserve'}
        for e in ledger:
            role = e.get('role') or reservations.get(e['call_id'], {}).get('role', 'unknown')
            role_stats[role][e['event']] += 1
            role_stats[role]['tokens'] += e.get('usage', {}).get('total_tokens', 0)
            if e['event'] == 'complete':
                role_latency[role].append(e['seconds'])
    lines += ['## 可审计API成本', '',
              f'账本记录请求尝试{counts["reserve"]}次、成功{counts["complete"]}次、失败{counts["failure"]}次；成功返回的实际总token为{actual:,}。',
              '', '| 环节 | 请求尝试 | 成功 | 失败 | 已知实际token | 成功调用中位秒数 |', '|---|---:|---:|---:|---:|---:|']
    for role, stats in sorted(role_stats.items()):
        median = f'{statistics.median(role_latency[role]):.1f}' if role_latency[role] else '—'
        lines.append(f'| {role} | {stats["reserve"]} | {stats["complete"]} | {stats["failure"]} | {stats["tokens"]:,} | {median} |')
    lines += ['', '不包含账本外三次成功的简短连通探测（共79 tokens），也不把失败连接当成已取得模型结果。失败/超时是否计费未知；预算保守地保留其完整预留。未核实平台单价，因此不编造人民币费用。',
              '', '全局上限260次请求；token预算按已知实际用量加失败/在途预留计算，上限180万。本次没有修改线上服务、LoRA权重或原benchmark文件。']
    (ROOT / 'experiment_results.md').write_text('\n'.join(lines) + '\n')
    save(ROOT / 'runs/api_cost_summary.json', {'counts': dict(counts), 'known_actual_tokens': actual,
         'committed_budget_tokens': sum(committed_tokens(x) for x in ledgers),
         'by_role': {k: dict(v) for k, v in role_stats.items()},
         'unledgered_successful_connectivity_tokens': 79})
    print(ROOT / 'experiment_results.md')


if __name__ == '__main__':
    main()
