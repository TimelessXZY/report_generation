"""Export existing research results, without exposing inference configuration.

Usage: python webapp/data/sync_benchmark.py --source /path/to/report_gen/benchmark
"""
import argparse
import json
import re
from pathlib import Path

DIMS = [
    ('D1_content_coverage', '输入内容覆盖度', 15, '保留草稿的关键事实、问题和建议，不遗漏重要信息。'),
    ('D2_factual_grounding', '事实可溯源与无幻觉', 15, '数字、案例、机构与政策均能追溯到草稿，不新增未经支持的事实。'),
    ('D3_opening_and_focus', '事件型开篇与议题聚焦', 10, '从具体事件切入，首段明确公共议题。'),
    ('D4_editorial_structure', '社论篇章结构', 15, '形成事件—问题—分析—建议的推进链，避免材料堆砌。'),
    ('D5_reasoning_and_evidence', '论证深度与证据整合', 10, '解释事实的意义、原因和落实条件，证据支撑判断。'),
    ('D6_pengpai_register', '澎湃语言与语体', 15, '理性、克制、有评论感，避免公文腔、口号和硬套话。'),
    ('D7_intra_article_consistency', '全文风格与立场一致性', 10, '视角、语气和立场前后一致，无明显风格断裂。'),
    ('D8_ending', '结尾收束质量', 5, '回扣议题，以具体落实方向或公共价值克制收束。'),
    ('D9_language_quality', '中文表达与成文质量', 5, '标题正文完整，语言顺畅，衔接自然，无明显语病。'),
]


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def export(source):
    results = source / 'results'
    rubric = (source / 'pengpai_rubric_0_5.md').read_text(encoding='utf-8')
    rubric_sections = {
        code: {'title': title.strip(), 'anchors': [
            {'score': int(score), 'description': description.strip()}
            for score, description in re.findall(r'^- ([0-5])：(.+)$', body, re.M)
        ]}
        for code, title, body in re.findall(r'### (D\d) ([^\n]+)\n(.*?)(?=\n### |\n## |\Z)', rubric, re.S)
    }
    if len(rubric_sections) != 9 or any(len(value['anchors']) != 6 for value in rubric_sections.values()):
        raise ValueError('Expected nine rubric dimensions, each with six score anchors')
    benchmark = read_rows(source / 'pengpai_shelun_benchmark_100.jsonl')
    models = [('Qwen2.5-7B-Instruct', 'Qwen2.5-7B 原模型'),
              ('Qwen2.5-7B-Instruct-pengpai-lora-v2', 'Qwen2.5-7B · LoRA v2')]
    generations = {key: {r['benchmark_id']: r for r in read_rows(results / f'{key}_generations.jsonl')} for key, _ in models}
    judgments = {key: {r['benchmark_id']: r['judgment'] for r in read_rows(results / f'{key}_judgments.jsonl')} for key, _ in models}
    # First occurrence of each theme, in the original benchmark order. Never select by scores.
    selected, themes = [], set()
    for row in benchmark:
        theme = row['metadata']['theme']
        if theme not in themes:
            selected.append(row)
            themes.add(theme)
        if len(selected) == 10:
            break
    if len(selected) != 10:
        raise ValueError('Need ten distinct themes')
    cases = []
    for row in selected:
        case = dict(row)
        case['models'] = []
        for key, label in models:
            generated = generations[key][row['benchmark_id']]['candidate_output']
            case['models'].append({'label': label, 'title': generated['title'], 'article': generated['article'], 'judgment': judgments[key][row['benchmark_id']]})
        cases.append(case)
    leaderboard = []
    comparison_models = {
        'Qwen2.5-7B-Instruct',
        'Qwen2.5-7B-Instruct-pengpai-lora-v2',
        'Meta-Llama-3-8B-Instruct',
        'gpt-5.5',
    }
    for path in sorted(results.glob('*_baseline_summary.json')):
        if path.name.removesuffix('_baseline_summary.json') not in comparison_models:
            continue
        summary = json.loads(path.read_text(encoding='utf-8'))
        summary['model_id'] = path.name.removesuffix('_baseline_summary.json')
        summary['is_controller'] = summary['model_id'] == models[1][0]
        leaderboard.append(summary)
    leaderboard.sort(key=lambda r: -r['final_total']['mean'])
    return {'total': len(benchmark), 'selection': '按原始 benchmark 顺序，选取前 10 个不同议题类别的首道题；不依据模型分数筛选。',
            'dimensions': [{'key': k, 'name': n, 'weight': w, 'check': c, 'anchors': rubric_sections[k[:2]]['anchors']} for k, n, w, c in DIMS],
            'leaderboard': leaderboard, 'cases': cases,
            'rubric': rubric}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('/home/admin2024/repos/report_gen/benchmark'))
    args = parser.parse_args()
    output = Path(__file__).with_name('benchmark.json')
    output.write_text(json.dumps(export(args.source), ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Exported benchmark to {output}')
