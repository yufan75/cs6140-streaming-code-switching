#!/usr/bin/env python3
"""Aggregate the Final multi-seed runs: mean ± std over seeds.

Reads the metrics files that evaluate.py wrote for each run in project_update_2/results/
and groups the runs by backbone (mBERT / XLM-R) and variant (multitask / switch-only).
A run is switch-only when its config has lambda_dur == 0. Folder names are not used.

Checks (the script stops on failure):
  - inside a group, the run configs are identical except for `seed` and `out`;
  - every group has the same set of seeds;
  - every metrics file is for the expected split.

Std is the sample standard deviation over seeds (ddof = 1). This is a different
quantity from sigma_universality in the metrics files, which is the population std
(ddof = 0) of per-pair F1 inside one run.

Outputs (in --out-dir): final_summary_<split>.json and final_summary_<split>.md.
Only numbers are read and written; no text from the dataset is involved.

Usage:
  python project_update_2/aggregate_seeds.py
  python project_update_2/aggregate_seeds.py --runs '*_v1.1_s*_20261130-*' --splits test validation
"""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
VARIANTS = ['multitask', 'switch_only']
VARIANT_NAME = {'multitask': 'multitask', 'switch_only': 'switch-only'}
BACKBONE_NAME = {'mbert': 'mBERT', 'xlmr': 'XLM-R'}
IGNORED_CONFIG_KEYS = {'seed', 'out'}

# (key in metrics "pooled", column name, needs a trained duration head)
POOLED_METRICS = [
    ('switch_f1', 'Switch F1', False),
    ('precision', 'P', False),
    ('recall', 'R', False),
    ('duration_accuracy_oracle_switch', 'Dur. acc', True),
    ('duration_macro_f1_oracle_switch', 'Dur. macro F1', True),
    ('joint_duration_macro_f1', 'Joint macro F1', True),
]
# (comparison name, group A, group B): the table reports B - A
COMPARISONS = [
    ('XLM-R - mBERT (multitask)', ('mbert', 'multitask'), ('xlmr', 'multitask')),
    ('XLM-R - mBERT (switch-only)', ('mbert', 'switch_only'), ('xlmr', 'switch_only')),
    ('switch-only - multitask (mBERT)', ('mbert', 'multitask'), ('mbert', 'switch_only')),
    ('switch-only - multitask (XLM-R)', ('xlmr', 'multitask'), ('xlmr', 'switch_only')),
]


def stats(values):
    """mean, sample std (ddof=1), min, max, n."""
    return {'mean': statistics.mean(values),
            'std': statistics.stdev(values) if len(values) > 1 else 0.0,
            'min': min(values), 'max': max(values), 'n': len(values)}


def load_runs(results, pattern):
    runs = []
    for d in sorted(results.glob(pattern)):
        cfg_file = d / 'config.json'
        if not cfg_file.exists():
            continue
        cfg = json.loads(cfg_file.read_text(encoding='utf-8'))
        variant = 'switch_only' if float(cfg['lambda_dur']) == 0 else 'multitask'
        runs.append({'dir': d, 'name': d.name, 'cfg': cfg, 'seed': int(cfg['seed']),
                     'group': (cfg['backbone'], variant)})
    if not runs:
        raise SystemExit(f'no runs match {results / pattern}')
    return runs


def check_groups(runs):
    groups = defaultdict(list)
    for r in runs:
        groups[r['group']].append(r)
    seed_sets = {g: sorted(r['seed'] for r in rs) for g, rs in groups.items()}
    if len({tuple(s) for s in seed_sets.values()}) != 1:
        raise SystemExit(f'groups have different seeds: {seed_sets}')
    for g, rs in groups.items():
        if len(set(seed_sets[g])) != len(seed_sets[g]):
            raise SystemExit(f'{g}: a seed appears twice: {[r["name"] for r in rs]}')
        ref = {k: v for k, v in rs[0]['cfg'].items() if k not in IGNORED_CONFIG_KEYS}
        for r in rs[1:]:
            cur = {k: v for k, v in r['cfg'].items() if k not in IGNORED_CONFIG_KEYS}
            diff = sorted(k for k in ref.keys() | cur.keys() if ref.get(k) != cur.get(k))
            if diff:
                raise SystemExit(f'{g}: {r["name"]} differs from {rs[0]["name"]} in {diff}')
    return groups, seed_sets[next(iter(seed_sets))]


def aggregate(groups, split):
    out = {}
    for (backbone, variant), rs in sorted(groups.items()):
        rs = sorted(rs, key=lambda r: r['seed'])
        metrics = []
        for r in rs:
            m = json.loads((r['dir'] / f'metrics_{split}.json').read_text(encoding='utf-8'))
            if m.get('split') != split:
                raise SystemExit(f'{r["name"]}: metrics_{split}.json says split={m.get("split")}')
            metrics.append(m)
        g = {'backbone': backbone, 'variant': variant,
             'runs': [r['name'] for r in rs], 'seeds': [r['seed'] for r in rs],
             'threshold': {'values': [m['threshold'] for m in metrics]},
             'pooled': {}, 'sigma_all': {}, 'per_pair': {}}
        g['threshold'].update(stats(g['threshold']['values']))
        for key, _, needs_dur in POOLED_METRICS:
            if needs_dur and variant == 'switch_only':
                continue  # duration head untrained (lambda_dur = 0): its scores mean nothing
            vals = [m['pooled'][key] for m in metrics]
            g['pooled'][key] = {'values': vals, **stats(vals)}
        vals = [m['universality']['sigma_all']['value'] for m in metrics]
        g['sigma_all'] = {'values': vals, **stats(vals)}
        for pair in sorted(metrics[0]['per_pair']):
            vals = [m['per_pair'][pair]['switch_f1'] for m in metrics]
            g['per_pair'][pair] = {'values': vals, **stats(vals)}
        out[f'{backbone}_{variant}'] = g
    return out


def compare(agg):
    rows = []
    for name, a, b in COMPARISONS:
        ga, gb = agg.get(f'{a[0]}_{a[1]}'), agg.get(f'{b[0]}_{b[1]}')
        if not ga or not gb:
            continue
        va, vb = ga['pooled']['switch_f1']['values'], gb['pooled']['switch_f1']['values']
        diff = statistics.mean(vb) - statistics.mean(va)
        larger_std = max(statistics.stdev(va), statistics.stdev(vb))
        rows.append({
            'comparison': name, 'metric': 'switch_f1',
            'mean_difference': diff,
            'larger_group_std': larger_std,
            'difference_over_std': diff / larger_std if larger_std else None,
            # same seed in both groups -> one paired difference per seed
            'seeds_b_higher': sum(y > x for x, y in zip(va, vb)),
            'n_seeds': len(va),
            'ranges_overlap': not (min(vb) > max(va) or min(va) > max(vb)),
        })
    return rows


def pct(s):
    return f"{100 * s['mean']:.2f} ± {100 * s['std']:.2f}"


def to_markdown(split, agg, comparisons, seeds):
    L = [f'# Final runs: mean ± std over seeds ({split})', '',
         f'Seeds: {", ".join(map(str, seeds))}. Std = sample std over seeds (ddof = 1). '
         'Scores in %. Each run uses its own validation-tuned threshold.', '',
         '## Pooled', '',
         '| Model | ' + ' | '.join(c for _, c, _ in POOLED_METRICS) + ' | σ (14 pairs) | Threshold |',
         '|---|' + '---|' * (len(POOLED_METRICS) + 2)]
    for g in agg.values():
        cells = [pct(g['pooled'][k]) if k in g['pooled'] else '—' for k, _, _ in POOLED_METRICS]
        t = g['threshold']
        L.append(f"| {BACKBONE_NAME[g['backbone']]} {VARIANT_NAME[g['variant']]} | "
                 + ' | '.join(cells)
                 + f" | {g['sigma_all']['mean']:.3f} ± {g['sigma_all']['std']:.3f}"
                 + f" | {t['min']:.2f}–{t['max']:.2f} |")
    L += ['', 'Switch F1 range over seeds (min–max):', '']
    for g in agg.values():
        s = g['pooled']['switch_f1']
        L.append(f"- {BACKBONE_NAME[g['backbone']]} {VARIANT_NAME[g['variant']]}: "
                 f"{100 * s['min']:.2f}–{100 * s['max']:.2f}")
    L += ['', '## Per-pair switch F1', '',
          '| Pair | ' + ' | '.join(f"{BACKBONE_NAME[g['backbone']]} {VARIANT_NAME[g['variant']]}"
                                    for g in agg.values()) + ' |',
          '|---|' + '---|' * len(agg)]
    pairs = next(iter(agg.values()))['per_pair']
    for pair in pairs:
        L.append(f'| {pair} | ' + ' | '.join(pct(g['per_pair'][pair]) for g in agg.values()) + ' |')
    L += ['', '## Switch F1 differences', '',
          'Difference = mean(B) − mean(A). "× std" divides it by the larger of the two groups\' std. '
          '"Seeds B higher" compares the two runs with the same seed.', '',
          '| B − A | Difference | × std | Seeds B higher | Ranges overlap |',
          '|---|---|---|---|---|']
    for c in comparisons:
        d = round(100 * c['mean_difference'], 2) + 0.0  # + 0.0 turns -0.0 into 0.0
        r = c['difference_over_std']
        ratio = '—' if r is None else f'{round(r, 1) + 0.0:.1f}'
        L.append(f"| {c['comparison']} | {d:+.2f} | {ratio} | "
                 f"{c['seeds_b_higher']}/{c['n_seeds']} | {'yes' if c['ranges_overlap'] else 'no'} |")
    L += ['', 'Switch-only runs have λ2 = 0, so their duration head is not trained; '
          'duration columns are left empty.', '']
    return '\n'.join(L)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--results', type=Path, default=HERE / 'results')
    p.add_argument('--runs', default='*_v1.1_s*_20261130-*',
                   help='glob for the run folders inside --results')
    p.add_argument('--splits', nargs='+', default=['test', 'validation'])
    p.add_argument('--out-dir', type=Path, default=None, help='default: --results')
    args = p.parse_args()
    out_dir = args.out_dir or args.results

    runs = load_runs(args.results, args.runs)
    groups, seeds = check_groups(runs)
    print(f'{len(runs)} runs, {len(groups)} groups, seeds {seeds}')
    for split in args.splits:
        agg = aggregate(groups, split)
        comps = compare(agg)
        summary = {'split': split, 'seeds': seeds, 'std': 'sample std over seeds (ddof = 1)',
                   'run_glob': args.runs, 'groups': agg, 'comparisons': comps}
        (out_dir / f'final_summary_{split}.json').write_text(
            json.dumps(summary, indent=2) + '\n', encoding='utf-8')
        (out_dir / f'final_summary_{split}.md').write_text(
            to_markdown(split, agg, comps, seeds), encoding='utf-8')
        print(f'wrote final_summary_{split}.json / .md')


if __name__ == '__main__':
    main()
