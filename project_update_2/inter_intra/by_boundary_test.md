# Switch prediction by punctuation before x_(t+1) (test, mean ± std over seeds)

| Model | Group | Positions | True switches | Switch rate | Switch F1 | Duration acc |
|---|---|---|---|---|---|---|
| mbert multitask | inter_proxy | 822 | 643 | 78.22% | 90.66 ± 0.08 | 92.04 ± 0.27 |
| mbert multitask | intra_proxy | 54844 | 3031 | 5.53% | 57.89 ± 0.39 | 51.60 ± 0.62 |
| mbert multitask | sentence_end | 822 | 643 | 78.22% | 90.66 ± 0.08 | 92.04 ± 0.27 |
| mbert multitask | clause_punct | 2312 | 1065 | 46.06% | 75.60 ± 0.70 | 50.74 ± 0.30 |
| mbert multitask | none | 52532 | 1966 | 3.74% | 45.84 ± 0.23 | 52.07 ± 1.12 |
| mbert switch-only | inter_proxy | 822 | 643 | 78.22% | 94.09 ± 0.33 | 49.07 ± 42.33 |
| mbert switch-only | intra_proxy | 54844 | 3031 | 5.53% | 60.48 ± 0.28 | 31.86 ± 2.45 |
| mbert switch-only | sentence_end | 822 | 643 | 78.22% | 94.09 ± 0.33 | 49.07 ± 42.33 |
| mbert switch-only | clause_punct | 2312 | 1065 | 46.06% | 78.08 ± 0.10 | 32.18 ± 2.62 |
| mbert switch-only | none | 52532 | 1966 | 3.74% | 49.92 ± 0.58 | 31.68 ± 4.92 |
| xlmr multitask | inter_proxy | 797 | 645 | 80.93% | 91.93 ± 0.30 | 91.81 ± 0.16 |
| xlmr multitask | intra_proxy | 48564 | 3053 | 6.29% | 58.34 ± 0.08 | 51.76 ± 0.79 |
| xlmr multitask | sentence_end | 797 | 645 | 80.93% | 91.93 ± 0.30 | 91.81 ± 0.16 |
| xlmr multitask | clause_punct | 2337 | 1075 | 46.00% | 74.94 ± 0.36 | 48.57 ± 0.71 |
| xlmr multitask | none | 46227 | 1978 | 4.28% | 47.52 ± 0.62 | 53.52 ± 0.92 |
| xlmr switch-only | inter_proxy | 797 | 645 | 80.93% | 93.51 ± 0.08 | 34.67 ± 49.64 |
| xlmr switch-only | intra_proxy | 48564 | 3053 | 6.29% | 60.40 ± 0.43 | 31.51 ± 5.09 |
| xlmr switch-only | sentence_end | 797 | 645 | 80.93% | 93.51 ± 0.08 | 34.67 ± 49.64 |
| xlmr switch-only | clause_punct | 2337 | 1075 | 46.00% | 76.38 ± 0.30 | 35.88 ± 3.59 |
| xlmr switch-only | none | 46227 | 1978 | 4.28% | 50.29 ± 0.83 | 29.11 ± 6.18 |

## True switches: cs_type × punctuation group

| Backbone | cs_type | sentence_end | clause_punct | none | % at sentence_end |
|---|---|---|---|---|---|
| mbert | inter | 463 | 46 | 351 | 53.8% |
| mbert | intra | 102 | 372 | 1072 | 6.6% |
| mbert | tag | 78 | 647 | 543 | 6.2% |
| xlmr | inter | 464 | 46 | 354 | 53.7% |
| xlmr | intra | 102 | 378 | 1075 | 6.6% |
| xlmr | tag | 79 | 651 | 549 | 6.2% |

- inter_proxy = sentence_end; intra_proxy = clause_punct + none.
- Proxy limits: abbreviations ("Dr.", "e.g.") count as sentence ends; a switch inside a sentence that follows a full stop of a quoted phrase is counted as inter.
