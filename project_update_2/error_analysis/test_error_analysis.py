import unittest
from error_analysis import validate_predictions, scored, features

class ValidationTests(unittest.TestCase):
 def setUp(self):
  self.rows=[dict(sequence_id='a',position=0,language_pair='ms_en',p_switch=.4,switch_pred=1,y_switch=1,y_duration=-1,duration_pred=0)]
  self.cfg={'max_len':128,'tokenizer_sha256':'h'}
  self.meta={'split':'test','threshold':.34,'max_len':128,'n_positions':1}
  self.official={'threshold':.34,'pooled':scored(self.rows,.34),'per_pair':{'ms_en':scored(self.rows,.34)}}
  self.raw={'a':dict(language_pair='ms_en',switch_labels=[1,-1],duration_labels=[-1,-1],tokenizer_sha256='h')}
 def check(self):return validate_predictions(self.rows,self.cfg,self.meta,.34,self.official,self.raw,{'a':'test'})
 def test_valid(self):self.assertEqual(self.check()['tp'],1)
 def test_duplicate(self):
  self.rows*=2
  with self.assertRaisesRegex(ValueError,'Duplicate'):self.check()
 def test_wrong_alignment(self):
  self.raw['a']['switch_labels'][0]=0
  with self.assertRaisesRegex(ValueError,'alignment'):self.check()
 def test_wrong_threshold(self):
  self.meta['threshold']=.5
  with self.assertRaisesRegex(ValueError,'threshold'):self.check()
 def test_masked_target(self):
  self.rows[0]['y_switch']=-1
  with self.assertRaisesRegex(ValueError,'Invalid/padded'):self.check()
 def test_missing_position(self):
  self.raw['a']['switch_labels']=[1,0,-1]
  with self.assertRaisesRegex(ValueError,'coverage'):self.check()
 def test_empty_metrics(self):
  s=scored([],.34);self.assertEqual(s['switch_f1'],0);self.assertIsNone(s['fpr']);self.assertIsNone(s['fnr'])
 def test_punctuation_uses_no_future_text(self):
  d=dict(language_pair='ms_en',languages=['ms','en'],language_ids=['ms','en'],text='a !',offsets=[[0,1],[2,3]],tokens=['a','!'],switch_labels=[1,-1])
  self.assertEqual(features(self.rows[0],{'a':d})[0],'none')
if __name__=='__main__':unittest.main()
