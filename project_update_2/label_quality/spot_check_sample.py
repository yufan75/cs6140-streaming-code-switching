#!/usr/bin/env python3
"""Sample sequences for a human spot check of the LLM language labels.

LOCAL ONLY. The CSV this script writes contains original SwitchLingua text,
so it must never be committed, uploaded, or shared (dataset license).
Keep the script and its output in local_tools/, outside the repo.

What it does
  1. Reads labeled_tokens.jsonl (mBERT; LID labels are the same for XLM-R).
  2. For each LLM-labeled pair, draws N random sequences (seed 6140:<pair>).
  3. Splits each sequence into whitespace words and gives each word the label
     of its subwords (punctuation / numbers / symbols are skipped).
  4. Writes one CSV row per word, with a short context window, for checking.

The terminal output shows only counts and label names, never text.
"""
import argparse
import csv
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

LLM_PAIRS = ['es_en', 'vi_en', 'ms_en', 'hi_en',
             'fr_en', 'de_en', 'it_en', 'philippines_en']
DEFAULT_DATA = ('~/Documents/NEU/CS6140/Project/data_local/v1.1/data-v1.1/'
                'mbert/combined/labeled_tokens.jsonl')
DEFAULT_OUT = '~/Documents/NEU/CS6140/Project/local_tools/spot_check'


def is_neutral(s):
    """True if s has only punctuation, symbols, numbers or spaces."""
    s = s.strip()
    return not s or all(unicodedata.category(c)[0] in 'PSNZ' for c in s)


def label_name(value, languages):
    """Show a label as a language code when it is an index into `languages`."""
    if isinstance(value, int) and isinstance(languages, list) and 0 <= value < len(languages):
        return str(languages[value])
    return str(value)


def word_rows(row):
    """Yield (word, label, mixed) for every checkable word of one sequence."""
    text, offsets = row['text'], row['offsets']
    labels, languages = row['language_ids'], row.get('languages')
    for m in re.finditer(r'\S+', text):
        w_start, w_end = m.start(), m.end()
        found = Counter()
        for (s, e), lab in zip(offsets, labels):
            if s == e or s >= w_end or e <= w_start:   # special token / no overlap
                continue
            if is_neutral(text[s:e]):                   # punctuation inside the word
                continue
            found[label_name(lab, languages)] += 1
        if found:
            yield m.group(), found.most_common(1)[0][0], len(found) > 1


def context(words, i, k=4):
    left = ' '.join(words[max(0, i - k):i])
    right = ' '.join(words[i + 1:i + 1 + k])
    return f'{left} 【{words[i]}】 {right}'.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=DEFAULT_DATA)
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--per-pair', type=int, default=10)
    ap.add_argument('--seed', default='6140')
    args = ap.parse_args()

    data, out = Path(args.data).expanduser(), Path(args.out).expanduser()
    resolved = out.resolve()
    if any((d / '.git').exists() for d in [resolved, *resolved.parents]):
        raise SystemExit('Refusing to write inside a git repo: output contains original text.')
    out.mkdir(parents=True, exist_ok=True)

    by_pair = defaultdict(list)
    with data.open(encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            by_pair[row['language_pair']].append(row)

    missing = [p for p in LLM_PAIRS if p not in by_pair]
    if missing:
        raise SystemExit(f'Pairs not found: {missing}. Pairs in file: {sorted(by_pair)}')

    csv_path = out / 'spot_check_words.csv'
    ids_path = out / 'sampled_sequence_ids.txt'     # ids only, no text
    legend, status = Counter(), Counter()
    print(f'{"pair":<16}{"sequences":>10}{"words":>8}{"mixed":>8}')

    with csv_path.open('w', newline='', encoding='utf-8-sig') as fc, ids_path.open('w') as fi:
        writer = csv.writer(fc)
        writer.writerow(['pair', 'sequence_id', 'word_no', 'word', 'label', 'mixed',
                         'context', 'wrong (1 = wrong)', 'correct_label', 'note'])
        for pair in LLM_PAIRS:
            rows = sorted(by_pair[pair], key=lambda r: r['sequence_id'])
            rng = random.Random(f'{args.seed}:{pair}')
            rng.shuffle(rows)
            n_seq = n_words = n_mixed = 0
            for row in rows:
                if n_seq == args.per_pair:
                    break
                items = list(word_rows(row))
                if not items:
                    continue
                words = [w for w, _, _ in items]
                for i, (w, lab, mixed) in enumerate(items):
                    writer.writerow([pair, row['sequence_id'], i, w, lab,
                                     'MIXED' if mixed else '', context(words, i), '', '', ''])
                    legend[lab] += 1
                    n_mixed += mixed
                n_seq += 1
                n_words += len(items)
                status[str(row.get('review_status'))] += 1
                fi.write(f'{pair}\t{row["sequence_id"]}\n')
            print(f'{pair:<16}{n_seq:>10}{n_words:>8}{n_mixed:>8}')

    print('\nLabel values in the sample:', dict(legend.most_common()))
    print('review_status of sampled sequences:', dict(status))
    print(f'\nWrote {csv_path}  (LOCAL ONLY: contains original text)')
    print(f'Wrote {ids_path}  (ids only)')


if __name__ == '__main__':
    main()
