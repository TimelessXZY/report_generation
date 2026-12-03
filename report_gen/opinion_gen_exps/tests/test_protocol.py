import unittest
from runners.core import task_input,words,limits,select
from evaluation.score import combine,rouge_l
class Protocol(unittest.TestCase):
 def test_reference_not_leaked(self):
  r={'instruction':'Task','input_argument':'Input','reference_argument':'SECRET'}
  self.assertEqual(task_input(r),'Task\n\nInput argument:\nInput');r['instruction']='Task Input';self.assertEqual(task_input(r),'Task Input')
 def test_combinations(self):
  expected=[['lose','lose','tie'],['lose','tie','win'],['tie','win','win']]
  for i,a in enumerate(['lose','tie','win']):
   for j,b in enumerate(['lose','tie','win']):self.assertEqual(combine(a,b),expected[i][j])
 def test_words(self):self.assertEqual(words("Don't use cherry-picked claims."),4)
 def test_lf(self):self.assertEqual(limits('Write 250–300 words'),(250,300))
 def test_rouge(self):self.assertEqual(rouge_l('a b','a b'),1);self.assertEqual(rouge_l('a b','c d'),0);self.assertEqual(rouge_l('a b','a c'),.5)
 def test_selection(self):self.assertEqual(select(['red apple','blue sky','red apple'],[.8,.3,.9]),[2])
if __name__=='__main__':unittest.main()

class Batching(unittest.TestCase):
 def test_wave_order_and_completion(self):
  from runners.batching import run_wave
  class Fake:
   def batch(self,ps,cap,t,seed):return [{'text':p,'seed':seed} for p in ps]
  def worker(n,llm):
   out=[]
   for i in range(n):out+=llm.batch([f'{n}:{i}'],10,.3,n)
   return out
  a=run_wave(Fake(),[0,1,3,2],worker,max_batch=2)
  b=run_wave(Fake(),[0,1,3,2],worker,max_batch=2)
  self.assertEqual(a,b);self.assertEqual([len(r) for r in a],[0,1,3,2])

class LengthVariants(unittest.TestCase):
 def test_natural_language(self):
  self.assertEqual(limits('between 150 and 200 words'),(150,200))
  self.assertEqual(limits('250 to 300 words'),(250,300))
 def test_absent(self):self.assertIsNone(limits('Write a passionate argument.'))
