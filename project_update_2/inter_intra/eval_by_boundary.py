#!/usr/bin/env python3
"""Cross-check for inter vs intra: score predictions by the punctuation before x_{t+1}.

Each position t is put in one group by the last non-space character of the text up to
and including subword x_t (closing quotes and brackets are skipped first):
  sentence_end : . ! ? 。 ！ ？ ؟ । …         -> proxy for inter-sentential
  clause_punct : , ; : ， 、 ； ： – —         -> part of the intra proxy
  none         : anything else               -> part of the intra proxy
Only the prefix x_0..x_t is used, as in streaming.

Runs LOCALLY: it reads labeled_tokens.jsonl (contains original text) only to compute the
groups. Everything it writes is text-free (counts and scores), so the output can be committed.
Needs eval_by_cs_type.py in the same folder (for the cs_type cross-tab and shared helpers).
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from eval_by_cs_type import load_cs_types, open_any, run_info, score

SENTENCE_END = set('.!?。！？؟।…')
CLAUSE = set(',;:，、；：–—')
CLOSING = set('"\'”’»」』）)]}')
DATA = '~/Documents/NEU/CS6140/Project/data_local/v1.1/data-v1.1/{}/combined/labeled_tokens.jsonl'
GROUPS = ['sentence_end', 'clause_punct', 'none']


def boundary(prefix):
    s = prefix.rstrip()
    while s and s[-1] in CLOSING:
        s = s[:-1].rstrip()
    if not s:
        return 'none'
    return 'sentence_end' if s[-1] in SENTENCE_END else 'clause_punct' if s[-1] in CLAUSE else 'none'


def load_groups(path):
    """sequence_id -> list of boundary groups, one per pipeline position."""
    out = {}
    with path.open(encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            text = r['text']
            out[r['sequence_id']] = [boundary(text[:e]) if e > 0 else 'none' for s, e in r['offsets']]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred-dir', required=True)
    ap.add_argument('--repo', default='.')
    ap.add_argument('--split', default='test')
    ap.add_argument('--data', default=DATA, help='path with {} for mbert / xlmr')
    ap.add_argument('--out', default='.')
    args = ap.parse_args()
    pred_dir, repo, out = (Path(x).expanduser() for x in (args.pred_dir, args.repo, args.out))
    out.mkdir(parents=True, exist_ok=True)

    types, _, _ = load_cs_types(repo)
    groups = {bb: load_groups(Path(args.data.format(bb)).expanduser()) for bb in ('mbert', 'xlmr')}

    pred_files = sorted(p for p in pred_dir.rglob(f'predictions_{args.split}.jsonl*')
                        if 'perhead' not in p.name and not p.name.endswith('_meta.json'))
    per_run, crosstab = {}, {}
    for pf in pred_files:
        run_id, backbone, seed, variant = run_info(pf, repo)
        bb = 'xlmr' if 'xlm' in backbone.lower() else 'mbert'
        g = groups[bb]
        by_group, problems = defaultdict(list), Counter()
        ct = Counter()
        for line in open_any(pf):
            r = json.loads(line)
            sid, t = r['sequence_id'], r['position']
            if sid not in g or t >= len(g[sid]):
                problems['position_not_found'] += 1
                continue
            grp = g[sid][t]
            by_group[grp].append(r)
            by_group['inter_proxy' if grp == 'sentence_end' else 'intra_proxy'].append(r)
            if r['y_switch'] == 1:
                ct[(types.get(sid, '?'), grp)] += 1
        per_run[run_id] = {'backbone': bb, 'seed': seed, 'variant': variant,
                           'problems': dict(problems),
                           'by_boundary': {k: score(v) for k, v in by_group.items()}}
        crosstab.setdefault(bb, {f'{a} | {b}': n for (a, b), n in sorted(ct.items())})
        print(f'{run_id}: {bb} seed {seed} {variant}, problems: {dict(problems) or "none"}')

    import statistics
    agg = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in per_run.values():
        for grp, m in r['by_boundary'].items():
            for k, v in m.items():
                agg[(r['backbone'], r['variant'])][grp][k].append(v)

    lines = [f'# Switch prediction by punctuation before x_(t+1) ({args.split}, mean ± std over seeds)', '',
             '| Model | Group | Positions | True switches | Switch rate | Switch F1 | Duration acc |',
             '|---|---|---|---|---|---|---|']
    summary = {}
    for (bb, var), byg in sorted(agg.items()):
        summary[f'{bb} | {var}'] = {}
        for grp in ['inter_proxy', 'intra_proxy'] + GROUPS:
            if grp not in byg:
                continue
            d = byg[grp]
            m = {k: (statistics.mean(v), statistics.stdev(v) if len(v) > 1 else 0.0) for k, v in d.items()}
            summary[f'{bb} | {var}'][grp] = {k: {'mean': a, 'std': b} for k, (a, b) in m.items()}
            lines.append(f'| {bb} {var} | {grp} | {int(m["positions"][0])} | {int(m["true_switches"][0])} | '
                         f'{100 * m["switch_rate"][0]:.2f}% | {100 * m["switch_f1"][0]:.2f} ± {100 * m["switch_f1"][1]:.2f} | '
                         f'{100 * m["duration_acc"][0]:.2f} ± {100 * m["duration_acc"][1]:.2f} |')

    lines += ['', '## True switches: cs_type × punctuation group', '',
              '| Backbone | cs_type | sentence_end | clause_punct | none | % at sentence_end |',
              '|---|---|---|---|---|---|']
    for bb, ct in crosstab.items():
        for typ in ['inter', 'intra', 'tag']:
            row = [ct.get(f'{typ} | {g}', 0) for g in GROUPS]
            tot = sum(row)
            lines.append(f'| {bb} | {typ} | {row[0]} | {row[1]} | {row[2]} | '
                         f'{100 * row[0] / tot if tot else 0:.1f}% |')
    lines += ['', '- inter_proxy = sentence_end; intra_proxy = clause_punct + none.',
              '- Proxy limits: abbreviations ("Dr.", "e.g.") count as sentence ends; a switch inside a '
              'sentence that follows a full stop of a quoted phrase is counted as inter.']

    (out / f'by_boundary_{args.split}.json').write_text(
        json.dumps({'per_run': per_run, 'summary': summary, 'crosstab_true_switches': crosstab},
                   indent=2), encoding='utf-8')
    (out / f'by_boundary_{args.split}.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n' + '\n'.join(lines))
    print(f'\nWrote {out}/by_boundary_{args.split}.json and .md (text-free)')


if __name__ == '__main__':
    main()
