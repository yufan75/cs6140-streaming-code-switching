"""Text-free, read-only diagnostics of frozen test predictions. No training/tuning."""
import argparse
import csv
import hashlib
import json
import math
import random
import itertools
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'project_update_2'))
from evaluate import score_group, to_item, boundary_kind
sys.path.insert(0, str(REPO / 'project_update_1'))
from pipeline import validate_row, read_jsonl
FOCUS = {'yue_en', 'philippines_en', 'ms_en'}
COUNT = ['positions', 'gold_switches', 'tp', 'fp', 'fn', 'tn']
FIELDS = COUNT + ['predicted_switches', 'prevalence', 'precision', 'recall', 'switch_f1', 'fpr', 'fnr']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(p):
    return json.loads(Path(p).read_text())


def ratio(a, b):
    return a / b if b else None


def enrich(s):
    out = {k: s[k] for k in COUNT}
    tp, fp, fn, tn = (s[k] for k in ['tp', 'fp', 'fn', 'tn'])
    require(tp+fp+fn+tn == s['positions'], 'Invalid confusion matrix')
    out.update(predicted_switches=tp+fp, prevalence=ratio(tp+fn, s['positions']),
               precision=ratio(tp, tp+fp) or 0., recall=ratio(tp, tp+fn) or 0.,
               switch_f1=ratio(2*tp, 2*tp+fp+fn) or 0., fpr=ratio(fp, fp+tn), fnr=ratio(fn, tp+fn))
    return out


def scored(rows, threshold):
    return enrich(score_group([to_item(r) for r in rows], threshold))


def combined(groups):
    return enrich({k: sum(g[k] for g in groups) for k in COUNT})


def write_csv(name, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with (HERE / 'results' / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summary(rows, keys, fields=FIELDS):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    result = []
    for key, group in sorted(groups.items()):
        out = dict(zip(keys, key)); out['n_seeds'] = len(group)
        for field in fields:
            values = [r[field] for r in group if r.get(field) is not None]
            out[field+'_mean'] = statistics.mean(values) if values else None
            out[field+'_sd'] = statistics.stdev(values) if len(values)>1 else None
        result.append(out)
    return result


def read_data(path):
    rows = read_jsonl(path)
    raw = {}
    for r in rows:
        validate_row(r)
        require(r['sequence_id'] not in raw, 'Duplicate raw sequence')
        require(r['neutral_policy']=='inherit_previous' and r['end_policy']=='observed', 'Wrong label policy')
        raw[r['sequence_id']] = r
    return raw


def validate_predictions(rows, cfg, meta, threshold, official, raw=None, splits=None):
    require(meta['split']=='test', 'Not test predictions')
    require(meta['threshold']==threshold==official['threshold'], 'Frozen threshold mismatch')
    require(meta['max_len']==cfg['max_len']==128, 'Expected max_len 128')
    seen = set()
    for r in rows:
        key = r['sequence_id'], r['position']
        require(key not in seen, 'Duplicate predicted position')
        seen.add(key)
        require(r['y_switch'] in (0,1), 'Invalid/padded target')
        require(0 <= r['p_switch'] <= 1 and math.isfinite(r['p_switch']), 'Invalid probability')
        require(r['switch_pred']==int(r['p_switch']>=threshold), 'Threshold decision mismatch')
        require(0 <= r['position'] < cfg['max_len']-2, 'Outside retained prefix')
        if raw is not None:
            d = raw[r['sequence_id']]; t = r['position']
            require(splits[r['sequence_id']]=='test', 'Non-test sequence')
            require(d['language_pair']==r['language_pair'], 'Pair mismatch')
            require(d['switch_labels'][t]==r['y_switch'], 'Switch alignment mismatch')
            require(d['duration_labels'][t]==r['y_duration'], 'Duration alignment mismatch')
            require(d['tokenizer_sha256']==cfg['tokenizer_sha256'], 'Tokenizer mismatch')
    require(len(seen)==meta['n_positions'], 'Meta coverage mismatch')
    if raw is not None:
        expected = {(sid,t) for sid,d in raw.items() if splits[sid]=='test'
                    for t,y in enumerate(d['switch_labels'][:cfg['max_len']-2]) if y>=0}
        require(seen==expected, 'Prediction coverage differs from retained valid test labels')
    actual = scored(rows, threshold)
    for k in COUNT+['precision','recall','switch_f1']:
        require(abs(actual[k]-official['pooled'][k]) < 1e-12, 'Official score mismatch: '+k)
    for pair, target in official['per_pair'].items():
        s = scored([r for r in rows if r['language_pair']==pair], threshold)
        for k in COUNT+['switch_f1']:
            require(abs(s[k]-target[k]) < 1e-12, 'Official pair score mismatch: '+pair+'/'+k)
    return actual


def features(r, raw):
    d = raw[r['sequence_id']]; t = r['position']; langs = d['language_ids']
    kind = boundary_kind(d['text'], d['offsets'], t)
    punct = {'sentence_punctuation':'sentence_end','clause_punctuation':'other','other_punctuation':'other',
             'non_punctuation':'none','unclassified':'unclassified'}[kind]
    current, nxt = langs[t:t+2]
    original = next(l for l in d['languages'] if l != 'en')
    direction = ('into_English' if current==original and nxt=='en' else
                 'back_to_original' if current=='en' and nxt==original else 'not_binary_switch')
    # Gold English run adjacent to this boundary: hindsight diagnostic, never an input feature.
    anchor = t if current=='en' else t+1 if nxt=='en' else None
    span = None
    if anchor is not None:
        left=right=anchor
        while left>0 and langs[left-1]=='en': left-=1
        while right+1<len(langs) and langs[right+1]=='en': right+=1
        span=right-left+1
    start,end = d['offsets'][t]
    cats = ['punctuation_'+punct]
    if any(c.isdigit() for c in d['text'][start:end]): cats.append('current_token_contains_number')
    if t<5: cats.append('prefix_under_5_subwords')
    if sum(v==1 for v in d['switch_labels'][:t])>=2: cats.append('at_least_2_prior_gold_switches')
    if d['tokens'][t].startswith('##'): cats.append('current_wordpiece_continuation')
    if t+1<len(langs) and d['tokens'][t+1].startswith('##'): cats.append('next_wordpiece_continuation_hindsight')
    if span is not None: cats.append('adjacent_English_1_2_subwords_hindsight' if span<=2 else 'adjacent_English_3plus_subwords_hindsight')
    return punct,direction,cats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mbert-data',type=Path)
    p.add_argument('--xlmr-data',type=Path)
    p.add_argument('--splits',type=Path)
    p.add_argument('--predictions-root',type=Path,help='Unpacked directory containing run-id subdirectories (searched recursively)')
    a=p.parse_args()
    roots=REPO/'project_update_2/results'
    raw={}
    splits={}
    if a.splits:
        sr=read_jsonl(a.splits); splits={r['sequence_id']:r['split'] for r in sr}
        require(len(splits)==len(sr),'Duplicate split sequence')
    datasets={'mbert':a.mbert_data,'xlmr':a.xlmr_data}
    for backbone,path in datasets.items():
        if path:
            require(bool(splits),'--splits required for raw data')
            raw[backbone]=read_data(path)
            require(set(raw[backbone])==set(splits),'Data and split IDs differ')
    final=[]; inventory=[]; pairs=[]; punctrows=[]; directions=[]; catsout=[]; samples=[]; caches={}; audit=[]; loaded_runs={}
    for run in sorted(roots.glob('*20261130*')):
        cfg=load(run/'config.json'); met=load(run/'metrics_test.json')
        model=cfg['backbone']+('_switch_only' if cfg['lambda_dur']==0 else '_multitask')
        base={'run':run.name,'model':model,'seed':cfg['seed'],'threshold':met['threshold']}
        scores={**met['per_pair'],'overall':met['pooled'],
                'remaining_11':combined([s for k,s in met['per_pair'].items() if k not in FOCUS])}
        for pair,s in scores.items(): final.append({**base,'pair':pair,**enrich(s)})
        pred=run/'predictions_test.jsonl'
        if a.predictions_root:
            found=list(a.predictions_root.glob('**/'+run.name+'/predictions_test.jsonl'))
            require(len(found)<=1,'Multiple prediction copies for '+run.name)
            if found: pred=found[0]
        inventory.append({**base,'predictions_available':pred.exists(),'raw_labels_available':cfg['backbone'] in raw})
        if pred.exists(): caches[run.name]=(run,pred,'final')
    # Historical seed 6140 results are a separate cohort; never add as a fourth seed.
    for name in ['mbert_v1.1_s6140_20261113-1805','xlmr_v1.1_s6140_20261113-1823']:
        run=roots/name
        if (run/'predictions_test.jsonl').exists(): caches[name]=(run,run/'predictions_test.jsonl','update2')
    for name,(run,pred,cohort) in caches.items():
        cfg=load(run/'config.json'); met=load(run/'metrics_test.json'); meta=load(run/'predictions_test_meta.json')
        threshold=load(run/'threshold.json')['threshold']; rows=read_jsonl(pred); bb=cfg['backbone']; data=raw.get(bb)
        model=bb+('_switch_only' if cfg['lambda_dur']==0 else '_multitask')
        base={'run':name,'cohort':cohort,'model':model,'seed':cfg['seed'],'threshold':threshold}
        validate_predictions(rows,cfg,meta,threshold,met,data,splits)
        if data is not None:
            require(hashlib.sha256(datasets[bb].read_bytes()).hexdigest()==cfg['data_sha256'], 'Data file hash mismatch')
        loaded_runs[name] = (base, rows, data)
        audit.append({**base,'n_predictions':len(rows),'raw_alignment_checked':data is not None,
                      'predictions_sha256':hashlib.sha256(pred.read_bytes()).hexdigest(),
                      'data_sha256':hashlib.sha256(datasets[bb].read_bytes()).hexdigest() if data else None,
                      'n_dropped_by_truncation':meta.get('n_dropped_by_truncation')})
        bypair=defaultdict(list)
        for r in rows: bypair[r['language_pair']].append(r)
        bypair['overall']=rows
        bypair['remaining_11']=[r for r in rows if r['language_pair'] not in FOCUS]
        for pair,rr in sorted(bypair.items()): pairs.append({**base,'pair':pair,**scored(rr,threshold)})
        if data is None: continue
        for pair,rr in sorted(bypair.items()):
            pg=defaultdict(list); dg=defaultdict(list); cg=defaultdict(list); errors=defaultdict(list)
            for r in rr:
                punct,direction,cats=features(r,data); pg[punct].append(r)
                if r['y_switch']==1: dg[direction].append(r)
                err='FP' if r['switch_pred']==1 and r['y_switch']==0 else 'FN' if r['switch_pred']==0 and r['y_switch']==1 else None
                if err:
                    errors[err].append(r)
                    for c in cats: cg[(err,c)].append(r)
            for category in ['none','sentence_end','other','unclassified']:
                punctrows.append({**base,'pair':pair,'punctuation':category,**scored(pg[category],threshold)})
            for direction in ['into_English','back_to_original','not_binary_switch']:
                ss=scored(dg[direction],threshold)
                directions.append({**base,'pair':pair,'direction':direction,'gold_switches':ss['gold_switches'],
                                   'tp':ss['tp'],'fn':ss['fn'],'recall':ratio(ss['tp'],ss['gold_switches'])})
            for (err,category),cr in sorted(cg.items()):
                catsout.append({**base,'pair':pair,'error':err,'category':category,'method':'automatic',
                                'count':len(cr),'error_denominator':len(errors[err]),'fraction':len(cr)/len(errors[err])})
            if pair in FOCUS:
                for err,er in sorted(errors.items()):
                    rng=random.Random('6140:'+name+':'+pair+':'+err)
                    for r in rng.sample(sorted(er,key=lambda r:(r['sequence_id'],r['position'])),min(5,len(er))):
                        pu,di,ca=features(r,data)
                        samples.append({**base,'pair':pair,'error':err,'sequence_id':r['sequence_id'],'position':r['position'],
                                        'p_switch':r['p_switch'],'automatic_categories':'|'.join(ca),
                                        'review_status':'pending','review_categories':'','review_note':''})
    matched=[]
    for (an,(ab,ar,ad)),(bn,(bb,br,bd)) in itertools.combinations(loaded_runs.items(),2):
        if ab['cohort']!=bb['cohort'] or ab['seed']!=bb['seed']: continue
        same_tokenizer=ab['model'].split('_')[0]==bb['model'].split('_')[0]
        if not same_tokenizer and (ad is None or bd is None): continue
        def indexed(rows,data):
            buckets=defaultdict(list)
            for r in rows:
                if same_tokenizer: key=(r['sequence_id'],r['position'])
                else:
                    d=data[r['sequence_id']]; t=r['position']
                    # Exact same observed prefix and next-token start; exclude ambiguous duplicates.
                    key=(r['sequence_id'],d['offsets'][t][1],d['offsets'][t+1][0])
                buckets[key].append(r)
            return {k:v[0] for k,v in buckets.items() if len(v)==1}
        ai=indexed(ar,ad); bi=indexed(br,bd)
        shared=[]; excluded=0
        for k in ai.keys() & bi.keys():
            x,y=ai[k],bi[k]
            compatible=x['y_switch']==y['y_switch'] and x['language_pair']==y['language_pair']
            if not same_tokenizer:
                da,db=ad[x['sequence_id']],bd[y['sequence_id']]
                compatible &= da['text_sha256']==db['text_sha256']
                compatible &= da['language_ids'][x['position']:x['position']+2]==db['language_ids'][y['position']:y['position']+2]
            if compatible: shared.append((x,y))
            else: excluded+=1
        for pair in ['overall']+sorted(FOCUS):
            group=[(x,y) for x,y in shared if pair=='overall' or x['language_pair']==pair]
            gold=[(x,y) for x,y in group if x['y_switch']==1]
            afn=sum(x['switch_pred']==0 for x,y in gold);bfn=sum(y['switch_pred']==0 for x,y in gold)
            common=sum(x['switch_pred']==y['switch_pred']==0 for x,y in gold)
            matched.append({'run_a':an,'run_b':bn,'pair':pair,'matching':'subword_index' if same_tokenizer else 'unique_exact_character_boundary',
                            'positions':len(group),'gold_switches':len(gold),'fn_a':afn,'fn_b':bfn,'shared_fn':common,
                            'fn_jaccard':ratio(common,afn+bfn-common),'total_positions_a':len(ar),'total_positions_b':len(br),
                            'incompatible_shared_keys_all_pairs':excluded})
    write_csv('matched_errors.csv',matched,['run_a','run_b','pair','matching','positions','gold_switches','fn_a','fn_b','shared_fn','fn_jaccard','total_positions_a','total_positions_b','incompatible_shared_keys_all_pairs'])
    train=[]
    for bb,data in raw.items():
        counters=defaultdict(Counter)
        for sid,d in data.items():
            c=counters[(d['language_pair'],splits[sid])];c['sequences']+=1
            c['valid_positions']+=sum(y>=0 for y in d['switch_labels'][:126]);c['gold_switches']+=d['switch_labels'][:126].count(1)
        train += [{'backbone':bb,'pair':pair,'split':split,**c} for (pair,split),c in sorted(counters.items())]
    write_csv('language_pair_metrics.csv',final)
    write_csv('language_pair_summary.csv',summary(final,['model','pair']))
    write_csv('prediction_metrics.csv',pairs)
    write_csv('punctuation_analysis.csv',punctrows,['run','cohort','model','seed','threshold','pair','punctuation']+FIELDS)
    write_csv('punctuation_summary.csv',summary([r for r in punctrows if r['cohort']=='final'],['model','pair','punctuation']))
    write_csv('direction_summary.csv',summary([r for r in directions if r['cohort']=='final'],['model','pair','direction'],['gold_switches','tp','fn','recall']))
    write_csv('switch_direction_analysis.csv',directions,['run','cohort','model','seed','threshold','pair','direction','gold_switches','tp','fn','recall'])
    write_csv('error_categories.csv',catsout,['run','cohort','model','seed','threshold','pair','error','category','method','count','error_denominator','fraction'])
    write_csv('review_sample.csv',samples)
    write_csv('data_support.csv',train)
    write_csv('input_inventory.csv',inventory)
    (HERE/'results/validation_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    # Three-seed error-pattern changes; no assertion about same erroneous positions.
    comparisons=[]
    lookup={(r['model'],r['seed'],r['pair']):r for r in final}
    for bb in ['mbert','xlmr']:
        for seed in [6140,6141,6142]:
            for pair in sorted({r['pair'] for r in final}):
                mt=lookup[(bb+'_multitask',seed,pair)]; sw=lookup[(bb+'_switch_only',seed,pair)]
                comparisons.append({'backbone':bb,'seed':seed,'pair':pair,**{k+'_delta_switch_only_minus_multitask':sw[k]-mt[k] for k in ['fp','fn','precision','recall','switch_f1']}})
    write_csv('model_comparison.csv',comparisons)
    print(json.dumps({'final_runs':len(inventory),'prediction_runs':len(caches),'raw_backbones':list(raw),'sampled_errors':len(samples)},indent=2))

if __name__=='__main__': main()
