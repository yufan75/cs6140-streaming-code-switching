#!/usr/bin/env python3
"""Count the results of the human spot check of LLM language labels.

Reads the CSV filled in by hand (spot_check_words.csv) and writes a summary
that contains NO original text: only counts, label names and sequence ids.
The summary files can be committed; the CSV itself must stay local.

Columns used: pair, sequence_id, label, wrong (1 = wrong), note.
Notes recognised: name, name-switch, name-switch-2, acronym, compound,
loanword, particle, affix, unsure (several notes may be separated by , or ;).
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_DIR = '~/Documents/NEU/CS6140/Project/local_tools/spot_check'
KNOWN = ['name', 'name-switch', 'name-switch-2', 'acronym', 'compound',
         'loanword', 'particle', 'affix', 'unsure']
ALIASES = {'缩写': 'acronym', '名字': 'name', '人名': 'name', '地名': 'name',
           'name switch': 'name-switch', 'name_switch': 'name-switch',
           'name-switch2': 'name-switch-2', 'name switch 2': 'name-switch-2',
           'name_switch_2': 'name-switch-2', 'name-switch x2': 'name-switch-2'}
NON_LANG = {'UNKNOWN', 'NEUTRAL', '-1', '-100', 'None'}


def read_rows(path):
    raw = path.read_bytes()
    for enc in ('utf-8-sig', 'mac_roman', 'cp1252'):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    first = text.splitlines()[0]
    delim = ';' if first.count(';') > first.count(',') else ','
    rows = list(csv.reader(text.splitlines(), delimiter=delim))
    header = [h.strip().lower() for h in rows[0]]
    col = {name: next(i for i, h in enumerate(header) if h.startswith(name))
           for name in ('pair', 'sequence_id', 'label', 'wrong', 'note')}
    return [{k: (r[i].strip() if i < len(r) else '') for k, i in col.items()}
            for r in rows[1:] if any(c.strip() for c in r)]


def parse_notes(note):
    out = []
    for part in note.replace(';', ',').split(','):
        p = part.strip().lower()
        if p:
            out.append(ALIASES.get(p, p))
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=DEFAULT_DIR)
    args = ap.parse_args()
    d = Path(args.dir).expanduser()
    rows = read_rows(d / 'spot_check_words.csv')

    pairs = list(dict.fromkeys(r['pair'] for r in rows))
    words, wrong, notes = Counter(), Counter(), defaultdict(Counter)
    other_notes = Counter()
    examples = defaultdict(list)          # note -> sequence ids (no text)
    switches = Counter()                  # word-level label changes per pair
    last = {}                             # sequence_id -> last language label

    for r in rows:
        p, sid = r['pair'], r['sequence_id']
        words[p] += 1
        if r['wrong'] in ('1', '1.0'):
            wrong[p] += 1
            examples['wrong'].append(sid)
        for n in parse_notes(r['note']):
            if n in KNOWN:
                notes[p][n] += 1
                if n in ('name-switch', 'name-switch-2') and sid not in examples[n]:
                    examples[n].append(sid)
            else:
                other_notes[n] += 1
        lab = r['label']
        if lab not in NON_LANG:
            if sid in last and last[sid] != lab:
                switches[p] += 1
            last[sid] = lab

    def false_sw(c):
        return c['name-switch'] + 2 * c['name-switch-2']

    lines = ['# Spot check of LLM language labels: summary (no original text)', '',
             '| Pair | Words | Wrong | Name | Name-switch (false switches) | '
             'Switches in sample | Acronym | Compound | Loanword | Unsure |',
             '|---|---|---|---|---|---|---|---|---|---|']
    tot = Counter()
    for p in pairs:
        c = notes[p]
        fs = false_sw(c)
        lines.append(f'| {p} | {words[p]} | {wrong[p]} | {c["name"]} | {fs} | {switches[p]} | '
                     f'{c["acronym"]} | {c["compound"]} | {c["loanword"]} | {c["unsure"]} |')
        for k, v in [('words', words[p]), ('wrong', wrong[p]), ('name', c['name']),
                     ('false', fs), ('switches', switches[p]), ('acronym', c['acronym']),
                     ('compound', c['compound']), ('loanword', c['loanword']),
                     ('unsure', c['unsure'])]:
            tot[k] += v
    lines.append(f'| **Total** | {tot["words"]} | {tot["wrong"]} | {tot["name"]} | {tot["false"]} | '
                 f'{tot["switches"]} | {tot["acronym"]} | {tot["compound"]} | '
                 f'{tot["loanword"]} | {tot["unsure"]} |')

    lo, hi = wilson(tot['wrong'], tot['words'])
    share = tot['false'] / tot['switches'] if tot['switches'] else 0.0
    lines += ['',
              f'- Word-level error rate: {tot["wrong"]}/{tot["words"]} = '
              f'{100 * tot["wrong"] / tot["words"]:.2f}% (95% Wilson CI {100 * lo:.2f}–{100 * hi:.2f}%).',
              f'- False switches caused by names: {tot["false"]} of {tot["switches"]} '
              f'word-level switches in the sample ({100 * share:.1f}%).',
              '- "Switches in sample" counts label changes between consecutive words '
              '(UNKNOWN skipped), so it is an approximation of the switch labels.',
              '', '## Sequence ids (for examples; no text)']
    for k in ('wrong', 'name-switch', 'name-switch-2'):
        lines.append(f'- {k}: {", ".join(dict.fromkeys(examples[k])) or "none"}')

    summary = '\n'.join(lines) + '\n'
    (d / 'spot_check_summary.md').write_text(summary, encoding='utf-8')
    (d / 'spot_check_summary.json').write_text(json.dumps({
        'per_pair': {p: {'words': words[p], 'wrong': wrong[p], 'switches': switches[p],
                         'false_switches': false_sw(notes[p]), **notes[p]} for p in pairs},
        'total': dict(tot), 'error_rate_ci95': [lo, hi],
        'examples': {k: list(dict.fromkeys(v)) for k, v in examples.items()}},
        indent=2), encoding='utf-8')

    print(summary)
    if other_notes:
        print('Unrecognised notes (check spelling):', dict(other_notes))
    print(f'Wrote {d / "spot_check_summary.md"} and .json (no original text)')


if __name__ == '__main__':
    main()
