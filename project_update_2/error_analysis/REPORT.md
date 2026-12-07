# Results and Error Analysis

We examined the held-out test predictions from mBERT and XLM-R, with multitask and switch-only training across three seeds. Each run kept its validation-selected threshold. We verified the prediction positions and gold labels and reproduced the official metrics. All F1 values below refer to the positive switch class.

The difficult pairs showed different error patterns. For mBERT multitask, mean switch F1 was 50.76% for yue, 55.53% for ph, and 59.44% for ms, compared with 67.77% over the remaining eleven pairs. The ph result was especially affected by false positives: precision was 48.37%, recall was 65.34%, and mean FP and FN counts were 407 and 201. In contrast, yue had similarly low precision and recall, both around 51%. Malay also showed limitations in both measures. These differences cannot be explained by class imbalance or training-set size alone.

Punctuation was strongly associated with recall. Using only the last observed character at each prediction boundary, mean mBERT multitask recall was 41.67% without punctuation, 98.10% after sentence-ending punctuation, and 90.45% after other punctuation. Without punctuation, recall fell to 24.24% for yue and 31.00% for ms. This is an observational comparison; it does not establish that adding punctuation would improve predictions.

Switching back to the original language was not always easier. For mBERT multitask, yue recall was 45.69% into English and 61.17% back to Cantonese. Malay showed the same direction of difference, whereas ph reversed it: 70.09% into English and 58.08% back. The pattern also depended on training objective.

Switch-only training reduced ph false positives for both backbones but increased false negatives on average. On 44,766 compatible character boundaries, the multitask models shared substantial missed-switch errors, with mean FN Jaccard of 71.52%. Cross-tokenizer matching excluded unmatched positions.

A manual review of thirty sampled errors identified name-related boundaries, same-language continuations after punctuation, and subword-boundary mistakes. These examples are descriptive and were not treated as labeling errors. The team's separate human review found one clear error among 1,446 words; its name-related switch counts measure policy sensitivity. The small reviewed ph/ms samples do not support widespread annotation error as the main explanation, but cannot exclude errors elsewhere. Larger samples and controlled interventions are needed to test the proposed explanations.
