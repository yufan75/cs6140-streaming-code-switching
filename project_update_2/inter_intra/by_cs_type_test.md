# Switch prediction by cs_type (test, mean ± std over seeds)

| Model | cs_type | Seeds | Positions | True switches | Switch rate | P | R | Switch F1 | Macro-pair F1 | Duration acc |
|---|---|---|---|---|---|---|---|---|---|---|
| mbert multitask | inter | 3 | 18538 | 860 | 4.64% | 65.50 ± 2.44 | 72.71 ± 1.21 | 68.89 ± 0.96 | 72.52 ± 0.78 | 75.41 ± 0.55 |
| mbert multitask | intra | 3 | 20465 | 1546 | 7.55% | 53.03 ± 2.27 | 56.12 ± 1.42 | 54.49 ± 0.57 | 53.37 ± 0.48 | 52.28 ± 0.59 |
| mbert multitask | tag | 3 | 16663 | 1268 | 7.61% | 67.80 ± 1.81 | 75.66 ± 1.96 | 71.48 ± 0.24 | 75.28 ± 0.17 | 54.28 ± 0.59 |
| mbert switch-only | inter | 3 | 18538 | 860 | 4.64% | 68.64 ± 0.77 | 74.53 ± 1.15 | 71.46 ± 0.15 | 74.16 ± 0.17 | 41.95 ± 25.33 |
| mbert switch-only | intra | 3 | 20465 | 1546 | 7.55% | 55.35 ± 1.02 | 58.45 ± 1.65 | 56.84 ± 0.61 | 55.83 ± 0.53 | 40.34 ± 3.81 |
| mbert switch-only | tag | 3 | 16663 | 1268 | 7.61% | 71.57 ± 0.78 | 77.47 ± 0.39 | 74.40 ± 0.25 | 77.10 ± 0.26 | 23.20 ± 3.76 |
| xlmr multitask | inter | 3 | 16663 | 864 | 5.19% | 65.29 ± 2.35 | 73.42 ± 0.97 | 69.09 ± 0.92 | 72.34 ± 0.85 | 77.02 ± 1.11 |
| xlmr multitask | intra | 3 | 18126 | 1555 | 8.58% | 53.48 ± 1.74 | 57.28 ± 1.76 | 55.28 ± 0.30 | 54.01 ± 0.50 | 53.53 ± 0.63 |
| xlmr multitask | tag | 3 | 14572 | 1279 | 8.78% | 67.93 ± 0.98 | 76.23 ± 2.10 | 71.83 ± 0.65 | 75.30 ± 0.71 | 52.74 ± 0.63 |
| xlmr switch-only | inter | 3 | 16663 | 864 | 5.19% | 70.62 ± 1.73 | 73.96 ± 0.90 | 72.24 ± 0.59 | 75.53 ± 0.32 | 32.41 ± 27.29 |
| xlmr switch-only | intra | 3 | 18126 | 1555 | 8.58% | 56.74 ± 0.98 | 56.59 ± 2.17 | 56.64 ± 0.59 | 55.29 ± 0.37 | 32.50 ± 6.28 |
| xlmr switch-only | tag | 3 | 14572 | 1279 | 8.78% | 72.65 ± 0.87 | 75.42 ± 1.14 | 74.00 ± 0.37 | 76.83 ± 0.13 | 31.30 ± 11.31 |

- cs_type is one label per sequence (from SwitchLingua), not one per switch.
- Macro-pair F1 averages the per-pair F1 inside each cs_type, so a cs_type is not helped or hurt just by which pairs it contains.
- Switch rate differs by cs_type; F1 at a low base rate is harder, so compare F1 together with the switch rate.
