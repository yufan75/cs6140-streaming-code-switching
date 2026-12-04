# Inter- vs intra-sentential switches (Final)

Owner: Yufan. Test split, Final runs (PR #27): mBERT and XLM-R × {multitask, switch-only} × seeds
6140/6141/6142; mean ± std over the 3 seeds. All files here are text-free.

## Definitions

**Main definition: the dataset's `cs_type`.** SwitchLingua gives each sequence one of three types:
`Intersentential`, `Intrasentential`, `Extra-sentential / Tag switching` (inter / intra / tag).
It is joined to the predictions by `sequence_id` from `deliverables/*/*/cs_type_*.jsonl`
(10 pairs) and `project_update_2/data_v1.1/relabel/*/cs_type.jsonl` (fr, de, it, philippines).
All 22,929 sequences have a type. It is a label per sequence, not per switch.

**Cross-check: punctuation before x_{t+1}.** Each position t is grouped by the last non-space
character of the text up to and including x_t (closing quotes and brackets skipped), using only
the prefix:

| Group | Characters | Role |
|---|---|---|
| `sentence_end` | `. ! ? 。 ！ ？ ؟ । …` | proxy for inter-sentential |
| `clause_punct` | `, ; : ， 、 ； ： – —` | part of the intra proxy |
| `none` | anything else | part of the intra proxy |

A comma does not count as a sentence end.

## Results (switch F1, test)

| Model | cs_type inter | cs_type intra | cs_type tag | sentence_end | clause_punct | none |
|---|---|---|---|---|---|---|
| mBERT multitask | 68.89 ± 0.96 | 54.49 ± 0.57 | 71.48 ± 0.24 | 90.66 ± 0.08 | 75.60 ± 0.70 | 45.84 ± 0.23 |
| mBERT switch-only | 71.46 ± 0.15 | 56.84 ± 0.61 | 74.40 ± 0.25 | 94.09 ± 0.33 | 78.08 ± 0.10 | 49.92 ± 0.58 |
| XLM-R multitask | 69.09 ± 0.92 | 55.28 ± 0.30 | 71.83 ± 0.65 | 91.93 ± 0.30 | 74.94 ± 0.36 | 47.52 ± 0.62 |
| XLM-R switch-only | 72.24 ± 0.59 | 56.64 ± 0.59 | 74.00 ± 0.37 | 93.51 ± 0.08 | 76.38 ± 0.30 | 50.29 ± 0.83 |

Switch rate (share of positions followed by a switch), mBERT / XLM-R: cs_type inter 4.6 / 5.2%,
intra 7.6 / 8.6%, tag 7.6 / 8.8%; sentence_end 78.2 / 80.9%, clause_punct 46.1 / 46.0%,
none 3.7 / 4.3%. Full tables: `by_cs_type_test.md`, `by_boundary_test.md`.

## Findings

1. **Intra-sentential switches are the hardest.** With `cs_type`, intra is 14–15 points below
   inter in all four models; the seed std is below 1 point. The gap stays with macro-pair F1
   (per-pair F1 averaged inside each type), so it is not caused by which pairs each type contains,
   and inter has the lowest switch rate, so it is not caused by the base rate either.
2. **The punctuation cross-check points the same way** (sentence_end ≫ intra proxy), and shows the
   likely reason: difficulty follows the cue before the switch. A switch after a sentence end is
   very predictable, a switch after a comma less so, and a switch with no punctuation before it is
   the hardest (F1 46–50).
3. **The sentence_end score is mostly the cue itself.** 78–81% of sentence-end positions are
   followed by a switch, so always predicting a switch there would already give F1 ≈ 87.8 (mBERT)
   / 89.4 (XLM-R); the models add about 2.5–6 points.
4. **The two definitions agree only in part.** Of the true switches in `cs_type` inter sequences,
   54% follow a sentence end and 41% follow no punctuation; in intra and tag sequences only 6–7%
   follow a sentence end. Tag switches mostly follow a comma (51%), which fits tags such as
   "you know?" and "right?".
5. **Duration** (multitask only; the switch-only duration head is untrained): accuracy is
   75–77% for cs_type inter vs 52–54% for intra and tag, and 92% after a sentence end. This is
   consistent with a switch at a sentence boundary starting a long (L) segment; the duration label
   distribution per group has not been checked.
6. Switch-only beats multitask in every group (about +2–3 points), as in PR #27.

## Limitations

- `cs_type` is one label per sequence; an "inter" sequence also contains switches that are not
  at a sentence boundary (finding 4).
- The punctuation proxy treats abbreviations ("Dr.", "e.g.") as sentence ends and ignores
  sentence boundaries without punctuation.
- Only 822 (mBERT) / 797 (XLM-R) test positions follow a sentence end.

## Files and reproduce

| File | Content |
|---|---|
| `eval_by_cs_type.py` | Scores predictions by `cs_type` (needs only text-free files). |
| `eval_by_boundary.py` | Punctuation cross-check; reads the local `labeled_tokens.jsonl`, writes only scores. |
| `by_cs_type_test.md` / `.json` | Results by `cs_type`. |
| `by_boundary_test.md` / `.json` | Results by punctuation group, and the cs_type × group cross-tab. |

```bash
# predictions: unzip final_runs_predictions_shaoyu.zip (team Drive) into a local folder
python3 eval_by_cs_type.py  --pred-dir <predictions> --repo <repo root> --out <out>
python3 eval_by_boundary.py --pred-dir <predictions> --repo <repo root> --out <out>
```
