#!/usr/bin/env python3
"""Inter- vs intra-sentential analysis: score predictions by the dataset's cs_type.

cs_type is SwitchLingua's own label, one per sequence:
  Intersentential / Intrasentential / Extra-sentential / Tag switching.
It is joined to predictions by sequence_id. Everything used and written here is
text-free (ids, labels, probabilities), so the output can be committed.

Inputs
  --pred-dir  folder with the unzipped final-run predictions; searched recursively
              for predictions_<split>.jsonl[.gz] (per-head files are skipped).
  --repo      repo root; cs_type files are read from deliverables/*/*/cs_type_*.jsonl
              and project_update_2/data_v1.1/relabel/*/cs_type.jsonl.
Output (--out): by_cs_type_<split>.json and by_cs_type_<split>.md
"""
import argparse
import gzip
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

SHORT = {'Intersentential': 'inter', 'Intrasentential': 'intra',
         'Extra-sentential / Tag switching': 'tag'}
ORDER = ['inter', 'intra', 'tag']


def load_cs_types(repo):
    files = sorted(repo.glob('deliverables/*/*/cs_type_*.jsonl')) + \
            sorted(repo.glob('project_update_2/data_v1.1/relabel/*/cs_type.jsonl'))
    types, pairs = {}, Counter()
    for f in files:
        for line in f.open(encoding='utf-8'):
            r = json.loads(line)
            types[r['sequence_id']] = SHORT.get(r['cs_type'], r['cs_type'])
            pairs[r['language_pair']] += 1
    return types, pairs, files


def open_any(p):
    return gzip.open(p, 'rt', encoding='utf-8') if p.suffix == '.gz' else p.open(encoding='utf-8')


def run_info(pred_file, repo):
    """backbone, seed and variant of a run, from its meta/config files."""
    run_dir = pred_file.parent
    meta = {}
    for m in run_dir.glob('predictions_*_meta.json'):
        if 'perhead' not in m.name:
            meta = json.loads(m.read_text())
            break
    run_id = run_dir.name
    backbone = meta.get('backbone') or run_id.split('_')[0]
    seed = re.search(r'_s(\d+)', run_id)
    variant = 'multitask'
    for cfg in (run_dir / 'config.json', repo / 'project_update_2' / 'results' / run_id / 'config.json'):
        if cfg.exists():
            c = json.loads(cfg.read_text())
            flat = c if not isinstance(c.get('training'), dict) else {**c, **c['training']}
            for k, v in flat.items():
                if re.search(r'lambda.*(2|dur)', k.lower()) and isinstance(v, (int, float)) and v == 0:
                    variant = 'switch-only'
            break
    if re.search(r'switch.?only|swonly|l2.?0\b', run_id.lower()):
        variant = 'switch-only'
    return run_id, backbone, seed.group(1) if seed else '?', variant


def score(rows):
    tp = sum(1 for r in rows if r['switch_pred'] == 1 and r['y_switch'] == 1)
    fp = sum(1 for r in rows if r['switch_pred'] == 1 and r['y_switch'] == 0)
    fn = sum(1 for r in rows if r['switch_pred'] == 0 and r['y_switch'] == 1)
    dur = [r for r in rows if r['y_switch'] == 1 and r['y_duration'] >= 0]
    p = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return {'positions': len(rows), 'true_switches': tp + fn,
            'switch_rate': (tp + fn) / len(rows) if rows else 0.0,
            'precision': p, 'recall': rc,
            'switch_f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            'duration_acc': (sum(r['duration_pred'] == r['y_duration'] for r in dur) / len(dur)) if dur else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred-dir', required=True)
    ap.add_argument('--repo', default='.')
    ap.add_argument('--split', default='test')
    ap.add_argument('--out', default='.')
    args = ap.parse_args()
    pred_dir, repo, out = (Path(x).expanduser() for x in (args.pred_dir, args.repo, args.out))
    out.mkdir(parents=True, exist_ok=True)

    types, type_pairs, files = load_cs_types(repo)
    print(f'cs_type files: {len(files)}, sequences: {len(types)}, pairs: {len(type_pairs)}')
    print('cs_type values:', dict(Counter(types.values())))

    pred_files = sorted(p for p in pred_dir.rglob(f'predictions_{args.split}.jsonl*')
                        if 'perhead' not in p.name and not p.name.endswith('_meta.json'))
    if not pred_files:
        raise SystemExit(f'No predictions_{args.split}.jsonl found under {pred_dir}')

    per_run = {}
    for pf in pred_files:
        run_id, backbone, seed, variant = run_info(pf, repo)
        groups, missing = defaultdict(list), 0
        by_pair_type = defaultdict(list)
        for line in open_any(pf):
            r = json.loads(line)
            t = types.get(r['sequence_id'])
            if t is None:
                missing += 1
                continue
            groups[t].append(r)
            by_pair_type[(t, r['language_pair'])].append(r)
        res = {t: score(v) for t, v in groups.items()}
        for t in res:   # macro over pairs inside each cs_type (controls for pair mix)
            f1s = [score(v)['switch_f1'] for (tt, _), v in by_pair_type.items() if tt == t]
            res[t]['macro_pair_switch_f1'] = sum(f1s) / len(f1s)
            res[t]['pairs'] = len(f1s)
        per_run[run_id] = {'backbone': backbone, 'seed': seed, 'variant': variant,
                           'missing_cs_type': missing, 'by_cs_type': res}
        print(f'{run_id}: {backbone} seed {seed} {variant}, positions without cs_type: {missing}')

    # mean ± std over seeds for each (backbone, variant)
    agg = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in per_run.values():
        for t, m in r['by_cs_type'].items():
            for k in ('switch_f1', 'macro_pair_switch_f1', 'duration_acc', 'switch_rate',
                      'positions', 'true_switches', 'precision', 'recall'):
                agg[(r['backbone'], r['variant'])][t][k].append(m[k])

    def ms(xs):
        return (statistics.mean(xs), statistics.stdev(xs) if len(xs) > 1 else 0.0)

    summary, lines = {}, [f'# Switch prediction by cs_type ({args.split}, mean ± std over seeds)', '',
                          '| Model | cs_type | Seeds | Positions | True switches | Switch rate | '
                          'P | R | Switch F1 | Macro-pair F1 | Duration acc |',
                          '|---|---|---|---|---|---|---|---|---|---|---|']
    for (bb, var), byt in sorted(agg.items()):
        summary[f'{bb} | {var}'] = {}
        for t in ORDER + sorted(set(byt) - set(ORDER)):
            if t not in byt:
                continue
            d = byt[t]
            s = {k: ms(v) for k, v in d.items()}
            summary[f'{bb} | {var}'][t] = {k: {'mean': v[0], 'std': v[1]} for k, v in s.items()}
            n = len(d['switch_f1'])
            pct = lambda k: f'{100 * s[k][0]:.2f} ± {100 * s[k][1]:.2f}'
            lines.append(f'| {bb} {var} | {t} | {n} | {int(s["positions"][0])} | {int(s["true_switches"][0])} | '
                         f'{100 * s["switch_rate"][0]:.2f}% | {pct("precision")} | {pct("recall")} | '
                         f'{pct("switch_f1")} | {pct("macro_pair_switch_f1")} | {pct("duration_acc")} |')
    lines += ['', '- cs_type is one label per sequence (from SwitchLingua), not one per switch.',
              '- Macro-pair F1 averages the per-pair F1 inside each cs_type, so a cs_type is not '
              'helped or hurt just by which pairs it contains.',
              '- Switch rate differs by cs_type; F1 at a low base rate is harder, so compare F1 '
              'together with the switch rate.']

    (out / f'by_cs_type_{args.split}.json').write_text(
        json.dumps({'per_run': per_run, 'summary': summary}, indent=2), encoding='utf-8')
    (out / f'by_cs_type_{args.split}.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n' + '\n'.join(lines))
    print(f'\nWrote {out}/by_cs_type_{args.split}.json and .md (text-free)')


if __name__ == '__main__':
    main()
