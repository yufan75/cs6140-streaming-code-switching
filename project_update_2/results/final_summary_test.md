# Final runs: mean ± std over seeds (test)

Seeds: 6140, 6141, 6142. Std = sample std over seeds (ddof = 1). Scores in %. Each run uses its own validation-tuned threshold.

## Pooled

| Model | Switch F1 | P | R | Dur. acc | Dur. macro F1 | Joint macro F1 | σ (14 pairs) | Threshold |
|---|---|---|---|---|---|---|---|---|
| mBERT multitask | 63.83 ± 0.49 | 61.21 ± 2.14 | 66.75 ± 1.55 | 58.30 ± 0.55 | 57.00 ± 0.70 | 35.12 ± 0.17 | 0.074 ± 0.001 | 0.32–0.34 |
| mBERT switch-only | 66.38 ± 0.21 | 64.15 ± 0.90 | 68.78 ± 1.02 | — | — | — | 0.070 ± 0.002 | 0.32–0.35 |
| XLM-R multitask | 64.32 ± 0.13 | 61.39 ± 1.58 | 67.60 ± 1.69 | 58.68 ± 0.63 | 57.65 ± 0.55 | 36.89 ± 0.56 | 0.072 ± 0.004 | 0.29–0.35 |
| XLM-R switch-only | 66.38 ± 0.29 | 65.64 ± 1.21 | 67.16 ± 1.46 | — | — | — | 0.071 ± 0.006 | 0.34–0.42 |

Switch F1 range over seeds (min–max):

- mBERT multitask: 63.27–64.14
- mBERT switch-only: 66.14–66.53
- XLM-R multitask: 64.17–64.42
- XLM-R switch-only: 66.05–66.60

## Per-pair switch F1

| Pair | mBERT multitask | mBERT switch-only | XLM-R multitask | XLM-R switch-only |
|---|---|---|---|---|
| ar_en | 71.48 ± 1.23 | 72.78 ± 1.01 | 69.58 ± 1.75 | 72.99 ± 1.13 |
| de_en | 65.69 ± 0.43 | 67.71 ± 0.17 | 66.49 ± 0.73 | 67.60 ± 0.88 |
| es_en | 66.38 ± 0.44 | 68.69 ± 0.99 | 66.57 ± 0.81 | 68.99 ± 1.64 |
| fr_en | 73.07 ± 1.30 | 75.54 ± 0.71 | 72.15 ± 0.76 | 73.80 ± 0.54 |
| hi_en | 64.86 ± 1.16 | 66.94 ± 0.95 | 66.51 ± 0.49 | 67.10 ± 0.23 |
| it_en | 64.32 ± 0.59 | 66.12 ± 1.32 | 66.39 ± 0.67 | 65.88 ± 0.93 |
| ja_en | 73.98 ± 1.70 | 77.29 ± 0.60 | 75.71 ± 1.31 | 78.19 ± 1.57 |
| ko_en | 80.35 ± 0.81 | 81.28 ± 0.64 | 79.58 ± 0.89 | 80.84 ± 0.72 |
| ms_en | 59.44 ± 1.33 | 60.12 ± 0.76 | 61.00 ± 1.10 | 63.04 ± 1.51 |
| philippines_en | 55.53 ± 1.13 | 59.53 ± 0.59 | 56.41 ± 0.29 | 59.29 ± 2.09 |
| ru_en | 62.80 ± 1.48 | 63.73 ± 0.53 | 63.65 ± 0.43 | 64.55 ± 0.42 |
| vi_en | 63.76 ± 0.94 | 67.50 ± 1.01 | 63.70 ± 1.31 | 67.67 ± 0.40 |
| yue_en | 50.76 ± 0.76 | 55.01 ± 1.29 | 50.39 ± 0.46 | 51.99 ± 0.55 |
| zh_en | 64.79 ± 0.28 | 65.91 ± 0.36 | 62.77 ± 0.54 | 65.83 ± 0.62 |

## Switch F1 differences

Difference = mean(B) − mean(A). "× std" divides it by the larger of the two groups' std. "Seeds B higher" compares the two runs with the same seed.

| B − A | Difference | × std | Seeds B higher | Ranges overlap |
|---|---|---|---|---|
| XLM-R - mBERT (multitask) | +0.49 | 1.0 | 3/3 | no |
| XLM-R - mBERT (switch-only) | +0.00 | 0.0 | 1/3 | yes |
| switch-only - multitask (mBERT) | +2.55 | 5.3 | 3/3 | no |
| switch-only - multitask (XLM-R) | +2.06 | 7.0 | 3/3 | no |

Switch-only runs have λ2 = 0, so their duration head is not trained; duration columns are left empty.
