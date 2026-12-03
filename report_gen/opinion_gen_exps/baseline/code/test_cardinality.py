import unittest,json
from test_transport_and_writer import FakeWriter
import adapters
TASK={'id':'test','scenario_date':'2026','question':'测试','evidence':[{'id':'E1','text':'材料'}]}
OP={'claim':'主张','reasoning':'理由','evidence_ids':['E1']}
class SplitWriter(FakeWriter):
 def __init__(self,persistent=False):super().__init__();self.split=False;self.repairs=0;self.persistent=persistent
 def chat(self,text,*args,**kwargs):
  if '上次回复未遵守本步骤' in text:
   self.prompts.append(text);self.repairs+=1
   return json.dumps({'opinions':[OP,OP] if self.persistent else [OP]})
  if '按反馈修改当前这一条观点' in text and not self.split:
   self.prompts.append(text);self.split=True;return json.dumps({'opinions':[OP,OP]})
  return super().chat(text,*args,**kwargs)
class Test(unittest.TestCase):
 def test_single_repair_recorded(self):
  c=SplitWriter();raw,trace=adapters.superwriter(TASK,c)
  self.assertEqual(c.repairs,1);self.assertEqual(len(c.prompts),26);self.assertEqual(len(adapters.opinions(raw)),4)
  self.assertEqual(sum(x['stage'].endswith('_cardinality_repair') for x in trace['stages']),1)
 def test_persistent_failure_retained(self):
  c=SplitWriter(True)
  with self.assertRaisesRegex(ValueError,'still invalid'):adapters.superwriter(TASK,c)
  self.assertEqual(c.repairs,1)
if __name__=='__main__':unittest.main()
