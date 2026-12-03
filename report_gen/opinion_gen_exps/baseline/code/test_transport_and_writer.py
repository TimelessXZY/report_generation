import json,tempfile,unittest,threading
from pathlib import Path
from unittest.mock import patch
import common,adapters
class FakeWriter:
 def __init__(self):self.prompts=[]
 def chat(self,text,*args,**kw):
  self.prompts.append(text)
  if '从大纲提取' in text:return json.dumps({'paragraphs':[{'content':str(i),'word_count':100} for i in range(4)]})
  if '返回{"opinions":[一条观点对象]}' in text:return json.dumps({'opinions':[{'claim':'主张','reasoning':'理由','evidence_ids':['E1']}]})
  return '规划或反馈'
class Test(unittest.TestCase):
 def test_writer_flow(self):
  c=FakeWriter();raw,trace=adapters.superwriter({'id':'test','scenario_date':'2026','question':'测试','evidence':[{'id':'E1','text':'材料'}]},c)
  self.assertEqual(len(c.prompts),25);self.assertEqual(len(adapters.opinions(raw)),4)
  self.assertEqual([s['stage'] for s in trace['stages']][:5],['task_design','design_check_0','design_refine_0','design_check_1','design_refine_1'])
  self.assertTrue(all('[E1] 材料' in p for p in c.prompts))
 def test_real_cache_semantics(self):
  calls=[]
  class Response:
   ok=True
   def json(self):return {'choices':[{'message':{'content':'answer'},'finish_reason':'stop'}],'usage':{'prompt_tokens':1,'completion_tokens':1}}
  def post(*a,**kw):calls.append(kw['json']);return Response()
  with tempfile.TemporaryDirectory() as tmp,patch.object(common,'ROOT',Path(tmp)),patch.object(common,'POST',post):
   p=Path(tmp)/'traces';c=common.Client(p);c.chat('same');c.chat('same')
   self.assertEqual(len(calls),2);self.assertNotEqual(calls[0]['seed'],calls[1]['seed'])
   c2=common.Client(p);c2.chat('same');c2.chat('same');self.assertEqual(len(calls),2)
   with patch.dict(common.CFG,{'run_id':'different_repeat'}):
    c3=common.Client(p);c3.chat('same');self.assertEqual(len(calls),3)
if __name__=='__main__':unittest.main()
