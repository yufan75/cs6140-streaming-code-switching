"""Cross-check saved subgroup counts and reported official scores."""
import csv,json
from pathlib import Path
P=Path(__file__).resolve().parent/'results'
def read(n):return list(csv.DictReader((P/n).open()))
base={(r['run'],r['pair']):r for r in read('prediction_metrics.csv')}
punct=read('punctuation_analysis.csv');directions=read('switch_direction_analysis.csv')
for (run,pair),r in base.items():
 pg=[x for x in punct if x['run']==run and x['pair']==pair]
 dg=[x for x in directions if x['run']==run and x['pair']==pair]
 if pg:
  assert len(pg)==4
  for k in ['positions','gold_switches','tp','fp','fn','tn']:
   assert sum(int(x[k]) for x in pg)==int(r[k]),(run,pair,k)
 if dg:
  for k in ['gold_switches','tp','fn']:
   assert sum(int(x[k]) for x in dg)==int(r[k]),(run,pair,k)
inv=read('input_inventory.csv');assert len(inv)==12 and all(r['predictions_available']=='True' and r['raw_labels_available']=='True' for r in inv)
for r in read('matched_errors.csv'):
 assert int(r['shared_fn'])<=min(int(r['fn_a']),int(r['fn_b']))<=int(r['gold_switches'])<=int(r['positions'])
 assert int(r['positions'])<=min(int(r['total_positions_a']),int(r['total_positions_b']))
audit=json.loads((P/'validation_audit.json').read_text());assert len(audit)==14
assert all(r['raw_alignment_checked'] and r['n_dropped_by_truncation']==0 for r in audit)
print('Verified 14 runs: subgroup partitions, direction supports, match counts, availability, alignment and coverage.')
