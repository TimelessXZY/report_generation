"""Local metrics, anonymous position-swapped packets and strict external-judge import."""
import argparse,collections,hashlib,json,random,re,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runners.core import task_input
RUBRICS={
'IF': 'You are an expert in argumentation theory. Compare which argument better fulfills the purpose and every requirement of the instruction (topic, stance, audience, style, strategy, key points). Ignore length. Do not let logical coherence, persuasiveness or clarity affect this judgment. Return pair_id, dimension, winner (A/B/tie), and a short specific reason.',
'Quality': 'You are an expert in argumentation theory. Compare argument quality: logical coherence, persuasiveness, comprehensiveness of content coverage, clarity of language, and structure. Return pair_id, dimension, winner (A/B/tie), and a short specific reason.'}
def read(path):return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
def write(path,x):path.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def jsonl(path,rows):path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
def combine(a,b):
    n={'win':1,'tie':0,'lose':-1};v=n[a]+n[b]
    return 'win' if v>0 else 'lose' if v<0 else 'tie'
def rouge_l(a,b):
    # Matches rouge_score default tokenizer (lowercase alphanumeric, no stemming).
    x=re.findall('[a-z0-9]+',a.lower());y=re.findall('[a-z0-9]+',b.lower());dp=[0]*(len(y)+1)
    for u in x:
        prev=0
        for j,v in enumerate(y,1):
            old=dp[j];dp[j]=prev+1 if u==v else max(dp[j],dp[j-1]);prev=old
    return 2*dp[-1]/(len(x)+len(y)) if x or y else 0.
def export(dest):
    rows=read(dest/'outputs.jsonl');data={r['id']:r for r in json.loads((ROOT/'ArgGenBench/data/test.json').read_text())}
    packets=[];mapping={};rng=random.Random(42)
    for r in rows:
        if r['id'] not in data:continue
        source=data[r['id']];order=rng.randrange(2)
        for dimension in RUBRICS:
            for swap in (0,1):
                gen_first=(order^swap)==0
                pid=hashlib.sha256(f'{r["id"]}|{r["method"]}|{dimension}|{swap}'.encode()).hexdigest()[:20]
                a,b=(r['answer'],source['reference_argument']) if gen_first else (source['reference_argument'],r['answer'])
                packets.append({'pair_id':pid,'dimension':dimension,'rubric':RUBRICS[dimension],'instruction':task_input(source),'Answer A':a,'Answer B':b})
                mapping[pid]={'id':r['id'],'method':r['method'],'dimension':dimension,'swap':swap,'generated_label':'A' if gen_first else 'B'}
    rng.shuffle(packets);out=dest/'evaluation';out.mkdir(exist_ok=True)
    # Never overwrite packets after any judging has been imported.
    if (out/'judgments.jsonl').exists():raise ValueError('Judgments exist; evaluation packets are frozen')
    jsonl(out/'packets.jsonl',packets);write(out/'mapping.private.json',mapping)
    for dim in RUBRICS:
        for swap in (0,1):
            filtered=[p for p in packets if p['dimension']==dim and mapping[p['pair_id']]['swap']==swap]
            jsonl(out/f'{dim}_order{swap}.jsonl',filtered)
    write(out/'generation_freeze.json',{'outputs_sha256':hashlib.sha256((dest/'outputs.jsonl').read_bytes()).hexdigest(),'manifest_sha256':hashlib.sha256((dest/'manifest.json').read_bytes()).hexdigest(),'rows':len(rows)})
    write(out/'rubric.json',{'version':'arggenbench-b5-t25-t26-adapted-v1','prompts':RUBRICS,'differences':['GPT-6 current assistant instead of GPT-4.1','A/B/tie JSON rather than Argument 1/2/Equally text','Public data has no separate requirements fields; use full original instruction','Current session is label-hidden evaluation, not isolated blinded evaluation'],'source_pdf_sha256':hashlib.sha256((ROOT/'docs/paper.pdf').read_bytes()).hexdigest()})
    print('Exported',len(packets),'judgments required')
def summary(dest):
    rows=read(dest/'outputs.jsonl');manifest=json.loads((dest/'manifest.json').read_text());split=manifest['split']
    data={r['id']:r for r in json.loads((ROOT/('configs/dev.json' if split=='dev' else 'ArgGenBench/data/test.json')).read_text())}
    judgments=read(dest/'evaluation/judgments.jsonl')
    if judgments:
        freeze=json.loads((dest/'evaluation/generation_freeze.json').read_text())
        if hashlib.sha256((dest/'outputs.jsonl').read_bytes()).hexdigest()!=freeze['outputs_sha256']:raise ValueError('Generation changed after judging freeze')
    mapping=json.loads((dest/'evaluation/mapping.private.json').read_text()) if (dest/'evaluation/mapping.private.json').exists() else {}
    seen=set();scored=collections.defaultdict(dict)
    for j in judgments:
        pid=j['pair_id']
        if pid in seen or pid not in mapping:raise ValueError('Duplicate/unknown judgment: '+pid)
        seen.add(pid);m=mapping[pid]
        if j['dimension']!=m['dimension'] or j['winner'] not in ('A','B','tie') or not j.get('reason'):raise ValueError('Invalid judgment')
        scored[(m['id'],m['method'])][(m['dimension'],m['swap'])]='tie' if j['winner']=='tie' else 'win' if j['winner']==m['generated_label'] else 'lose'
    enriched=[]
    for r in rows:
        s=scored[(r['id'],r['method'])];r=dict(r);r['ROUGE_L']=rouge_l(r['answer'],data[r['id']]['reference_argument']) if 'reference_argument' in data[r['id']] else None
        for dim in RUBRICS:r[dim]=combine(s[(dim,0)],s[(dim,1)]) if (dim,0) in s and (dim,1) in s else None
        r['Overall']=('lose' if r['LF']==0 else combine(r['IF'],r['Quality'])) if r['IF'] is not None and r['Quality'] is not None else None
        enriched.append(r)
    groups={};lines=['# 实验结果（自动汇总）','','外部评分未完成的指标为 null，不使用内部裁判替代。胜率分数=(win+0.5*tie)/n。LF 使用0–1比例；未指定长度的题目LF记null并排除LF分母，Overall不施加长度惩罚；各分母见summary.json。','', '|方法|完成/计划|失败|LF|ROUGE-L|外评分 n|IF 分数|Quality 分数|Overall 分数|平均输出 token|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for method in manifest['methods']:
        g=[r for r in enriched if r['method']==method];n=len(g)
        if not n:continue
        out={'n':n,'planned':len(manifest['ids']),'failures':sum(r['status']!='ok' for r in g),'LF':sum(r['LF'] for r in g if r['LF'] is not None)/sum(r['LF'] is not None for r in g) if any(r['LF'] is not None for r in g) else None,'LF_n':sum(r['LF'] is not None for r in g),'LF_not_applicable':sum(r['LF'] is None for r in g),'ROUGE_L':sum(r['ROUGE_L'] for r in g)/n if all(r['ROUGE_L'] is not None for r in g) else None,'mean_completion_tokens':sum(r['cost']['completion_tokens'] for r in g)/n,'mean_prompt_tokens':sum(r['cost']['prompt_tokens'] for r in g)/n,'mean_calls':sum(r['cost']['calls'] for r in g)/n,'mean_inference_seconds':sum(r['cost']['inference_seconds'] for r in g)/n}
        for dim in ('IF','Quality','Overall'):
            counts=collections.Counter(r[dim] for r in g if r[dim] is not None);nn=sum(counts.values());out[dim]={'n':nn,'counts':dict(counts),'score':(counts['win']+.5*counts['tie'])/nn if nn else None}
        groups[method]=out
        fmt=lambda v:'待评' if v is None else f'{v:.3f}'
        lines.append(f'|{method}|{n}/{out["planned"]}|{out["failures"]}|{fmt(out["LF"])}|{fmt(out["ROUGE_L"])}|{out["Overall"]["n"]}|{fmt(out["IF"]["score"])}|{fmt(out["Quality"]["score"])}|{fmt(out["Overall"]["score"])}|{out["mean_completion_tokens"]:.0f}|')
    write(dest/'summary.json',{'methods':groups,'external_judgments_received':len(seen),'external_judgments_expected':len(mapping),'external_complete':bool(mapping) and len(seen)==len(mapping)})
    jsonl(dest/'scored_outputs.jsonl',enriched);(dest/'SUMMARY.md').write_text('\n'.join(lines)+'\n')
    # Topic-cluster paired bootstrap, only complete paired observations.
    comparisons={};rng=random.Random(20261123)
    for baseline in ('B0','B1','B2'):
        for metric in ('LF','ROUGE_L','IF','Quality','Overall'):
            values=collections.defaultdict(dict)
            for r in enriched:
                v=r.get(metric)
                if v is not None and r['method'] in ('Ours',baseline):values[r['id']][r['method']]=(r['topic'],{'win':1.,'tie':.5,'lose':0.}.get(v,v) if isinstance(v,str) else v)
            clusters=collections.defaultdict(list)
            for pair in values.values():
                if len(pair)==2:clusters[pair['Ours'][0]].append(pair['Ours'][1]-pair[baseline][1])
            names=sorted(clusters)
            if len(names)<2:continue
            samples=[]
            for _ in range(2000):
                ds=[v for name in rng.choices(names,k=len(names)) for v in clusters[name]];samples.append(sum(ds)/len(ds))
            samples.sort();ds=[v for vs in clusters.values() for v in vs]
            comparisons[f'Ours-{baseline}:{metric}']={'paired_n':len(ds),'topics':len(names),'difference':sum(ds)/len(ds),'ci95':[samples[50],samples[1949]]}
    write(dest/'bootstrap.json',comparisons)
    print('\n'.join(lines))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['export','summary']);p.add_argument('run');a=p.parse_args();dest=ROOT/'results'/a.run
    (export if a.action=='export' else summary)(dest)
