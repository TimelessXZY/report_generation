"""Offline final audit and Markdown report for the completed 100-item run."""
import json
import shutil
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rsi.core import BENCH,digest,read_jsonl,save
from rsi.evaluation import DIMENSIONS,paired,summarize
from rsi.api import committed_tokens


def main():
    folder=ROOT/'runs/full_100_gpu_v1'
    result=json.loads((folder/'result.json').read_text())
    exports=json.loads((folder/'export_manifest.json').read_text())
    data={r['benchmark_id']:r for r in read_jsonl(BENCH/'pengpai_shelun_benchmark_100.jsonl')}
    original={r['benchmark_id']:r for r in read_jsonl(folder/'lora_generations.jsonl')}
    manifest=json.loads((folder/'evaluation_manifest.json').read_text())
    writer=json.loads((folder/'writer_manifest.json').read_text())
    assert writer['device']=='cuda:0' and writer['quantization']=='none' and writer['dtype']=='bfloat16'
    assert digest((BENCH/'pengpai_shelun_benchmark_100.jsonl').read_bytes())==manifest['benchmark_sha256']
    assert digest((ROOT/'runs/pilot_v2/frozen_candidate.json').read_bytes())==manifest['frozen_harness_sha256']
    assert writer['source_sha256']==digest((folder/'source_initial/scripts/full_local_writer.py').read_bytes())
    for name,expected in manifest['source_hashes'].items():
        assert digest((ROOT/name).read_bytes())==expected,name
    weights=[3,3,2,3,2,3,2,1,1]
    keyset=set(json.loads((BENCH/'results/Qwen2.5-7B-Instruct-pengpai-lora-v2_baseline_summary.json').read_text()))
    pools={}
    file_hashes={}
    for kind,paths in exports.items():
        generations=read_jsonl(paths['generations']);judgments=read_jsonl(paths['judgments'])
        assert len(generations)==len(judgments)==100
        assert {r['benchmark_id'] for r in generations}==set(data)
        assert {r['benchmark_id'] for r in judgments}==set(data)
        candidates={r['benchmark_id']:r for r in generations}
        for row in generations:
            bid=row['benchmark_id'];source=data[bid]
            for key in ('instruction','input','reference_output'):
                assert row[key]==source[key],(kind,bid,key)
            if kind!='gpt':
                assert row['inference']['device']=='cuda:0' and not row['inference']['truncated']
            if kind=='lora':
                assert row['candidate_output']==original[bid]['candidate_output']
            if kind=='harness':
                trace=json.loads((folder/'items'/bid/'harness_generation.json').read_text())
                assert row['candidate_output']==trace['candidate_output']
                assert trace['initial_article_sha256']==digest(original[bid]['candidate_output'])
        for row in judgments:
            j=row['judgment'];d=j['dimensions'];bid=row['benchmark_id']
            assert all(type(d[name]['score']) is int and 0<=d[name]['score']<=5 for name in DIMENSIONS)
            total=sum(w*d[name]['score'] for w,name in zip(weights,DIMENSIONS))
            assert total==j['raw_total']
            caps=[item['cap'] for item in j['triggered_caps']]
            assert min([total]+caps)==j['final_total']
            saved=json.loads((folder/'items'/bid/({'lora':'lora_judgment','harness':'harness_judgment','gpt':'gpt_judgment'}[kind]+'.json')).read_text())
            assert saved['judgment']==j
        summary=json.loads(Path(paths['summary']).read_text())
        assert keyset<=set(summary),(kind,'summary schema')
        assert summary['count']==100 and summary['generation']['success_count']==100
        assert abs(summary['final_total']['mean']-summarize(judgments)['mean'])<1e-6
        pools[kind]=judgments
        file_hashes.update({value:digest(Path(value).read_bytes()) for value in paths.values()})
    assert result['harness_vs_fresh_lora']==paired(pools['harness'],pools['lora'])
    events=read_jsonl(folder/'api/api_ledger.jsonl')
    reserves=[e for e in events if e['event']=='reserve']
    terminal=[e for e in events if e['event'] in ('complete','failure')]
    assert len(reserves)==len(terminal)==len({e['call_id'] for e in reserves})
    assert len(reserves)<=600 and committed_tokens(events)<=3500000
    lines=['# 全100题GPU推理与冻结harness评测报告','',
        '本轮用本地LoRA v2重新生成全部100题，随后应用上一轮冻结的一轮修订harness，并按同一Qwen72B裁判评测三组文章。未进行新的策略搜索。','',
        '| 系统 | 题数 | 均分 |','|---|---:|---:|']
    names={'lora':'新LoRA原文','harness':'新LoRA＋冻结harness','gpt':'静态GPT历史输出，重新评分'}
    for kind in ('lora','harness','gpt'):
        lines.append(f'| {names[kind]} | 100 | {result["summaries"][kind]["mean"]:.2f} |')
    p=result['harness_vs_fresh_lora']
    lines+=['',f'harness相对同一批新LoRA：{p["delta"]:+.2f}分，配对bootstrap 95%区间{p["bootstrap_95"]}，胜/平/负={p["wins"]}/{p["ties"]}/{p["losses"]}。',
        '', '## 九维表现','', '| 维度 | 新LoRA | 加harness | 静态GPT |','|---|---:|---:|---:|']
    for d in DIMENSIONS:
        values=[result['summaries'][kind]['dimensions'][d] for kind in ('lora','harness','gpt')]
        lines.append(f'| {d} | {values[0]:.2f} | {values[1]:.2f} | {values[2]:.2f} |')
    lines+=['','## 解释边界','',
        '这是新裁判下的全量成绩，不能直接与历史GPT裁判的87.70／93.00相减。全部100题也包含之前开发题，不能称全新独立测试。编辑、复核和主评使用同一Qwen72B，仍有共同漏检与偏好风险。',
        '',f'实际改文{result["articles_changed"]}/100；其余保留原LoRA文章。逐题补丁状态：`{json.dumps(result["patch_status_counts"],ensure_ascii=False)}`。',
        '', '## 推理与成本','',
        'GPU推理使用BF16、无量化、贪心解码，batch_size=8，100篇累计68,644个输出tokens，生成用时约365.1秒，没有输出截断。原报告服务已恢复并通过HTTP200检查。',
        '', '标准生成记录的inference耗时/usage描述LoRA批量生成。harness的额外远程核查、复核及评测调用单独记入本轮API账本，不能把LoRA批次耗时当作端到端harness延迟。',
        '', '运行中第80题编辑回复持续为非法JSON，十次回复均留档；补齐格式失败回退处理后，再次两次格式失败仍保留LoRA原文，标记audit_rejected/needs_review并正常纳入100题评分。此处变更了错误处理，未改变提示词、解码或评分规则。旧代理中断造成的连接失败也全部保留账本，恢复当前环境代理后断点继续。',
        '',f'API请求尝试{len(reserves)}次；已知成功调用tokens为{sum(e.get("usage",{}).get("total_tokens",0) for e in events):,}。失败与取消请求计费未知，预算中保守保留完整预留。限流后采用退避，曾停止额外对照worker以降低并发。',
        '', '## 标准结果文件','']
    for kind,paths in exports.items():
        lines.append(f'- {names[kind]}：`{Path(paths["generations"]).name}`；`{Path(paths["judgments"]).name}`；`{Path(paths["summary"]).name}`。')
    lines+=['','全部标准JSON位于本报告同目录benchmark/results；完整逐题轨迹位于rsi_writing_agents/runs/full_100_gpu_v1/items。']
    report='\n'.join(lines)+'\n'
    (ROOT/'full_100_evaluation_report.md').write_text(report)
    target=BENCH/'results/Qwen2.5-7B-Instruct-pengpai-lora-v2-harness-fixed-v1-fresh-greedy-20261017_report.md'
    target.write_text(report)
    snapshot=folder/'source_final'
    for parent in ('rsi','scripts','configs','tests'):
        for src in (ROOT/parent).glob('*'):
            if src.is_file() and src.suffix in ('.py','.json'):
                dest=snapshot/parent/src.name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest)
    save(folder/'verification.json',{'verified_at':time.time(),'all_100_fresh_gpu':True,
        'all_100_articles_and_scores_per_system':True,'input_and_frozen_policy_unchanged':True,
        'score_arithmetic_recomputed':True,'standard_summary_schema_matches':True,
        'all_api_attempts_terminal':True,'budget_passed':True,'export_hashes':file_hashes})
    print('Verified all 100 fresh GPU outputs, paired scores, standard exports and bounded API accounting.')
    print(target)


if __name__=='__main__':
    main()
