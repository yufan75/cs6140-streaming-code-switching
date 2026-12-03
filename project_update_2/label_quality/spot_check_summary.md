# Spot check of LLM language labels: summary (no original text)

| Pair | Words | Wrong | Name | Name-switch (false switches) | Switches in sample | Acronym | Compound | Loanword | Unsure |
|---|---|---|---|---|---|---|---|---|---|
| es_en | 183 | 0 | 0 | 0 | 11 | 0 | 0 | 0 | 0 |
| vi_en | 189 | 0 | 4 | 8 | 26 | 0 | 0 | 0 | 0 |
| ms_en | 192 | 0 | 7 | 1 | 14 | 0 | 0 | 0 | 0 |
| hi_en | 162 | 0 | 7 | 6 | 41 | 0 | 0 | 0 | 0 |
| fr_en | 202 | 0 | 2 | 2 | 13 | 0 | 0 | 0 | 0 |
| de_en | 167 | 1 | 4 | 1 | 11 | 0 | 3 | 0 | 0 |
| it_en | 157 | 0 | 2 | 0 | 13 | 1 | 0 | 0 | 0 |
| philippines_en | 194 | 0 | 3 | 0 | 42 | 2 | 0 | 0 | 0 |
| **Total** | 1446 | 1 | 29 | 18 | 171 | 3 | 3 | 0 | 0 |

- Word-level error rate: 1/1446 = 0.07% (95% Wilson CI 0.01–0.39%).
- False switches caused by names: 18 of 171 word-level switches in the sample (10.5%).
- "Switches in sample" counts label changes between consecutive words (UNKNOWN skipped), so it is an approximation of the switch labels.

## Sequence ids (for examples; no text)
- wrong: de_en:8e3f9a07c453:004445:004
- name-switch: vi_en:26e5d66e65bb:001901:001, vi_en:26e5d66e65bb:007337:001, ms_en:e7c9e2acc79a:003691:001, de_en:8e3f9a07c453:000646:001
- name-switch-2: vi_en:26e5d66e65bb:002730:001, vi_en:26e5d66e65bb:004171:002, vi_en:26e5d66e65bb:008002:002, hi_en:c9491f7b14b0:006427:001, hi_en:c9491f7b14b0:008017:001, hi_en:c9491f7b14b0:004455:001, fr_en:62970a8adc63:006269:002
