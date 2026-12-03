import collections,json,time
from pathlib import Path
from common import ROOT,CFG,save
methods=CFG['methods']+['Ours_v2']
while True:
 rows=[];done=0
 for m in methods:
  gens=[json.loads(f.read_text()) for f in (ROOT/'generation'/m).glob('PP*.json')];status=collections.Counter(x['status'] for x in gens);judges=[]
  for j in range(2):
   es=[json.loads(f.read_text()) for f in (ROOT/'evaluation'/f'judge{j}'/m).glob('PP*.json')];judges.append(dict(collections.Counter(x['status'] for x in es)))
  rows.append({'method':m,'generation':dict(status),'judges':judges});done+=status['ok']+sum(x.get('ok',0)+x.get('empty_generation',0) for x in judges)
 now=time.strftime('%Y-%m-%d %H:%M:%S %z');save(ROOT/'logs/live_progress.json',{'time':now,'rows':rows,'packets_complete':done,'expected':450})
 txt=f'# 实验进度\n\n更新时间：{now}。完成状态不代表优劣，最终报告须等待完整配对评审。\n\n|方法|生成成功/30|生成失败|裁判A完成/30|裁判B完成/30|\n|---|---:|---:|---:|---:|\n'
 for r in rows:txt+=f"|{r['method']}|{r['generation'].get('ok',0)}|{r['generation'].get('failed',0)}|{sum(r['judges'][0].get(k,0) for k in ['ok','empty_generation'])}|{sum(r['judges'][1].get(k,0) for k in ['ok','empty_generation'])}|\n"
 txt+='\n限流恢复：`logs/transport_recovery.jsonl`；总流程：`logs/finish_run.log`。\n';(ROOT/'PROGRESS.md').write_text(txt)
 if done==450:break
 time.sleep(30)
