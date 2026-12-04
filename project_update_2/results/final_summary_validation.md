# Final runs: mean ± std over seeds (validation)

Seeds: 6140, 6141, 6142. Std = sample std over seeds (ddof = 1). Scores in %. Each run uses its own validation-tuned threshold.

## Pooled

| Model | Switch F1 | P | R | Dur. acc | Dur. macro F1 | Joint macro F1 | σ (14 pairs) | Threshold |
|---|---|---|---|---|---|---|---|---|
| mBERT multitask | 64.26 ± 0.32 | 62.86 ± 2.16 | 65.80 ± 1.76 | 59.10 ± 0.38 | 58.00 ± 0.53 | 37.21 ± 0.37 | 0.082 ± 0.001 | 0.32–0.34 |
| mBERT switch-only | 67.50 ± 0.41 | 66.48 ± 0.78 | 68.56 ± 1.20 | — | — | — | 0.074 ± 0.002 | 0.32–0.35 |
| XLM-R multitask | 63.74 ± 0.18 | 61.97 ± 1.47 | 65.66 ± 1.46 | 58.11 ± 0.21 | 57.28 ± 0.23 | 36.63 ± 0.68 | 0.080 ± 0.003 | 0.29–0.35 |
| XLM-R switch-only | 66.85 ± 0.28 | 67.20 ± 1.05 | 66.54 ± 1.48 | — | — | — | 0.084 ± 0.001 | 0.34–0.42 |

Switch F1 range over seeds (min–max):

- mBERT multitask: 63.89–64.49
- mBERT switch-only: 67.07–67.88
- XLM-R multitask: 63.61–63.95
- XLM-R switch-only: 66.54–67.08

## Per-pair switch F1

| Pair | mBERT multitask | mBERT switch-only | XLM-R multitask | XLM-R switch-only |
|---|---|---|---|---|
| ar_en | 65.79 ± 0.91 | 68.65 ± 1.11 | 64.97 ± 1.04 | 69.04 ± 0.70 |
| de_en | 68.65 ± 1.69 | 71.37 ± 1.19 | 70.50 ± 1.32 | 73.70 ± 0.14 |
| es_en | 70.76 ± 1.22 | 72.77 ± 0.76 | 69.65 ± 0.17 | 72.83 ± 0.32 |
| fr_en | 75.99 ± 0.03 | 76.76 ± 0.11 | 73.47 ± 0.63 | 77.23 ± 0.50 |
| hi_en | 66.17 ± 0.53 | 71.22 ± 0.54 | 65.36 ± 0.46 | 68.59 ± 0.17 |
| it_en | 64.55 ± 0.73 | 64.71 ± 0.35 | 64.84 ± 1.23 | 64.46 ± 0.89 |
| ja_en | 75.93 ± 1.47 | 79.09 ± 0.23 | 76.63 ± 0.27 | 78.76 ± 1.62 |
| ko_en | 79.72 ± 0.85 | 81.60 ± 0.51 | 79.62 ± 0.77 | 83.16 ± 0.42 |
| ms_en | 58.33 ± 0.68 | 60.66 ± 0.91 | 57.90 ± 1.06 | 58.95 ± 0.49 |
| philippines_en | 52.44 ± 1.23 | 57.85 ± 1.16 | 53.90 ± 0.66 | 57.69 ± 0.86 |
| ru_en | 63.15 ± 1.15 | 63.10 ± 1.32 | 62.76 ± 1.27 | 65.82 ± 0.77 |
| vi_en | 69.10 ± 0.44 | 69.99 ± 1.27 | 66.48 ± 1.10 | 71.47 ± 0.65 |
| yue_en | 50.00 ± 1.01 | 55.77 ± 1.15 | 49.42 ± 0.26 | 51.49 ± 0.44 |
| zh_en | 64.83 ± 0.73 | 66.90 ± 0.53 | 62.04 ± 0.53 | 65.23 ± 0.42 |

## Switch F1 differences

Difference = mean(B) − mean(A). "× std" divides it by the larger of the two groups' std. "Seeds B higher" compares the two runs with the same seed.

| B − A | Difference | × std | Seeds B higher | Ranges overlap |
|---|---|---|---|---|
| XLM-R - mBERT (multitask) | -0.52 | -1.6 | 0/3 | yes |
| XLM-R - mBERT (switch-only) | -0.64 | -1.6 | 0/3 | yes |
| switch-only - multitask (mBERT) | +3.24 | 7.9 | 3/3 | no |
| switch-only - multitask (XLM-R) | +3.11 | 11.0 | 3/3 | no |

Switch-only runs have λ2 = 0, so their duration head is not trained; duration columns are left empty.
