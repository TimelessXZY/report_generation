import json,unittest
import adapters
TASK={'id':'test','question':'测试题','scenario_date':'2026-01-01','evidence':[{'id':'E1','text':'测试材料'}]}
DRAFT=json.dumps({'opinions':[{'claim':'测试主张','reasoning':'测试解释','evidence_ids':['E1']}]},ensure_ascii=False)
class Fake:
 def __init__(self):self.calls=[]
 def chat(self,text,*args,**kw):
  self.calls.append(text)
  if '<winner>' in text:return '<winner>2</winner>'
  if '<critique>' in text:return '<critique>检查</critique><answer>'+DRAFT+'</answer>'
  return DRAFT
class Test(unittest.TestCase):
 def test_som(self):
  c=Fake();raw,d=adapters.creative(TASK,'P1',c);self.assertEqual(len(c.calls),6);self.assertEqual(raw,DRAFT);self.assertFalse(d['winner_fallback'])
 def test_hetero(self):
  c=Fake();raw,d=adapters.creative(TASK,'P2',c);self.assertEqual(len(c.calls),16);self.assertEqual(len(d['snapshots']),3);self.assertTrue(all(len(s)==5 for s in d['snapshots']));self.assertEqual(raw,DRAFT)
 def test_distant(self):
  import torch
  cls=adapters.upstream_class('P3',1);o=object.__new__(cls);o.method_config={};o.top_k_distant=2
  emb=torch.tensor([[1.,0.],[.9,.1],[-1.,0.],[0.,1.]])
  result=o._format_distant_peers(0,['a','b','c','d'],emb)
  self.assertIn('Agent 3:',result);self.assertIn('Agent 4:',result);self.assertNotIn('Agent 2:',result);self.assertNotIn('Agent 1:',result)
 def test_independent_cache(self):
  from common import digest
  self.assertNotEqual(digest(['r1',0,{}]),digest(['r1',1,{}]));self.assertNotEqual(digest(['r1',0,{}]),digest(['r2',0,{}]))
if __name__=='__main__':unittest.main()
