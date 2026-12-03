"""Render saved, frozen results; no model calls and no changes to selection."""
import json
import sys
from pathlib import Path


def render(directory):
    p=Path(directory)
    s=json.loads((p/'summary.json').read_text());m=json.loads((p/'manifest.json').read_text())
    rows=['# 观点生成 RSI 外环：小规模实验记录','',
          '本记录由已保存结果生成。分数来自固定提示的同模型评测器，不等于人工标注准确率。','',
          '**自动实验记录不构成生产激活结论；需结合逐例结果及发布复核。**','',
          '## 设置','',f"- 模型：`{m['model']}`；temperature=0；两个提议角色；未执行完整质询/写作。",
          '- 2 个开发案例、4 个验证案例、4 个保留测试案例，均为模拟材料；每版本每例一次。',
          '- 改进器仅看到开发集及过去候选是否被接受，不看到验证/测试案例和答案。',
          f"- {m['rounds']} 轮候选改进；真实 API 调用 {s['total_api_calls']} 次；晋升 {s['promotions']} 次，均仅作用于实验数据库。",'',
          '## 固定评测结果','',
          '| 条件 | 验证均分 | 保留测试均分 | 保留测试满分案例 |','|---|---:|---:|---:|',
          f"| 基线 | {s['validation_baseline']['mean_score']:.4f} | {s['test_baseline']['mean_score']:.4f} | {s['test_baseline']['perfect']}/4 |",
          f"| 最终冻结版本 | {s['validation_final']['mean_score']:.4f} | {s['test_final']['mean_score']:.4f} | {s['test_final']['perfect']}/4 |",'',
          f"测试阶段丢失的原满分案例：{s['test_lost_successes']}。基线复用标记：{s['test_reused_baseline']}。",'',
          '## 演化记录','']
    for h in s['history']:
        rows += [f"### 第 {h['iteration']} 轮",'',f"父版本：`{h['parent']}`；候选：`{h.get('candidate','未生成')}`。",'',
                 '```json',json.dumps(h,ensure_ascii=False,indent=2),'```','']
    a=json.loads((p/'baseline_test.json').read_text());b=json.loads((p/'final_test.json').read_text())
    rows+=['## 保留测试逐例结果','','| 案例 | 基线 | 最终版本 |','|---|---:|---:|']
    for x,y in zip(a,b):rows.append(f"| {x['case_id']} | {x['score']:.2f} | {y['score']:.2f} |")
    rows+=['','## 解释边界','',
           '- 合成样本少，没有真实专家盲评和多次重复；不能声称统计显著或泛化能力已经得到证实。',
           '- 基线与候选使用相同预算和评测提示；同模型生成与评分仍存在相关错误。',
           '- 已验证的是：提案、回放、固定门控、继承父版本、拒绝无增益补丁、冻结后测试的机制。',
           '- 正式服务未启用任何候选；自动实验晋升不能代替专家生产审批。',
           '- 参照 manifest.json 复核数据/源代码指纹，参照 calls.jsonl 查看成本；原始观点和评分均保留在 JSON。','']
    if (p/'release_review.json').exists():
        review=json.loads((p/'release_review.json').read_text())
        rows+=['## 发布复核','', '```json',json.dumps(review,ensure_ascii=False,indent=2),'```','']
    (p/'RESULTS.md').write_text('\n'.join(rows))
    return p/'RESULTS.md'

if __name__=='__main__':print(render(sys.argv[1]))
