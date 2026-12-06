"""Apply recorded manual review notes to the fixed Update 2 sample.
Notes describe error patterns, not corrected gold labels. No raw text.
"""
import csv,json
from collections import Counter
from pathlib import Path
P=Path(__file__).resolve().parent/'results'
NOTES=[
('tag_like_return','Return to a short native tag after a longer English segment.'),
('clause_insertion','English clause starts without punctuation at the boundary.'),
('repeated_mixing','English resumes after a short native segment.'),
('short_English_insertion','Return after an English occupation word; names also occur earlier in context.'),
('named_entity_boundary','Return after an English place name. This does not establish an annotation error.'),
('named_entity_context','Names surround this native-labelled boundary; interpretation depends on the written-form policy.'),
('punctuation_same_language','A comma is followed by continuation in the same gold language.'),
('quotation_same_language','An opening quote follows an English reporting phrase; English continues.'),
('clause_continuation','Native clause continues at a boundary predicted as a switch.'),
('one_token_early_neutral','Prediction precedes punctuation inherited as English; gold return occurs after punctuation.'),
('English_lexical_insertion','English noun begins after native context; loanword status is not established.'),
('sentence_boundary_missed','English sentence begins after a full stop.'),
('clause_insertion','English clause begins after native context; a comma occurs earlier, not immediately at boundary.'),
('short_English_insertion','An isolated English noun begins; native material follows before a named entity.'),
('clause_return','Native phrase follows a longer English clause.'),
('punctuation_same_language','Full stop is followed only by a closing quote with inherited English label.'),
('clause_continuation','Native phrase continues after native context.'),
('clause_continuation','Native demonstrative continues the native phrase; a later switch is nearby.'),
('one_token_early_neutral','Prediction precedes inherited punctuation; gold return occurs after punctuation.'),
('clause_continuation','Native noun follows native determiners.'),
('named_entity_boundary','Return to Cantonese after a Latin-script personal name.'),
('named_entity_boundary|repeated_mixing','Return after a title, followed by another title insertion.'),
('named_entity_boundary','Return after Latin initials that appear to refer to a person; identity is unverified.'),
('named_entity_boundary|short_observed_context','English brand name starts after only two observed subwords.'),
('punctuated_insertion|unknown_nearby','Comma precedes English insertion; nearby UNKNOWN affects later boundaries, not this valid target.'),
('punctuation_same_language','Full stop separates English-labelled material from more English; no gold switch here.'),
('English_continuation','English sentence continues after an English word.'),
('punctuation_same_language','Full stop separates two native-language segments.'),
('punctuation_same_language','Question mark is followed by native continuation.'),
('within_word_subword','Prediction falls inside an English word split into continuation subwords.')]

def main():
 rows=list(csv.DictReader((P/'review_sample.csv').open()))
 rows=[r for r in rows if r['run']=='mbert_v1.1_s6140_20261113-1805']
 if len(rows)!=30: raise ValueError('Expected unchanged 30-item historical sample')
 # Protect positional notes against accidental changes in sampling or ordering.
 ids=[(r['sequence_id'],int(r['position'])) for r in rows]
 manifest=P/'review_keys.json'
 if manifest.exists() and json.loads(manifest.read_text())!=[list(k) for k in ids]: raise ValueError('Sample changed: repeat review')
 manifest.write_text(json.dumps(ids,indent=2)+'\n')
 counts=Counter()
 for r,(categories,note) in zip(rows,NOTES):
  r['review_status']='human_reviewed';r['review_categories']=categories;r['review_note']=note
  for c in categories.split('|'): counts[(r['pair'],r['error'],c)]+=1
 with (P/'reviewed_examples.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]), lineterminator="\n");w.writeheader();w.writerows(rows)
 with (P/'review_category_counts.csv').open('w',newline='') as f:
  w=csv.writer(f, lineterminator="\n");w.writerow(['pair','error','category','count','sample_denominator','method'])
  for (pair,err,c),n in sorted(counts.items()):w.writerow([pair,err,c,n,5,'human_reviewed'])
 all_rows=list(csv.DictReader((P/'review_sample.csv').open()))
 reviewed={(r['run'],r['sequence_id'],r['position']):r for r in rows}
 for r in all_rows:
  key=(r['run'],r['sequence_id'],r['position'])
  if key in reviewed:
   for field in ['review_status','review_categories','review_note']: r[field]=reviewed[key][field]
 with (P/'review_sample.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(all_rows[0]), lineterminator="\n");w.writeheader();w.writerows(all_rows)
 print('Recorded 30 manually reviewed case analyses; categories overlap; no gold labels changed.')
if __name__=='__main__':main()
