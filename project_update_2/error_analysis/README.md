# Task 4: Error analysis

## Research questions and scope

Why are yue–English, Filipino–English (ph), and Malay–English (ms) difficult? Are errors mainly false alarms or missed switches? Are missing punctuation cues and switching direction associated with errors? Do models miss the same boundaries?

This folder adds diagnostics only. It does not retrain models, select thresholds on test, repeat the team's switch-only experiment, or change data labels. Analysis is based on main commit `08c015d`, including PRs #27–#32. The existing [final summary](../results/final_summary_test.md), [inter/intra analysis](../inter_intra/README.md), [label-quality report](../label_quality/README.md), `demo.py`, `data_v1.1_stats.md`, and `RELABEL_V1_1.md` were checked before analysis.

## Data and evaluation method

All 12 final runs are included: mBERT / XLM-R × multitask / switch-only × seeds 6140, 6141, 6142. Test predictions came from `final_runs_predictions_shaoyu.zip`; labels and both splits came from the formal `data-v1.1_combined.zip`. Both archives were obtained from the shared project Drive. Raw inputs remain outside the repository. `input_inventory.csv` records availability. Historical Update 2 seed 6140 runs are retained as a separate cohort for the existing qualitative sample; they are never counted as additional seeds. Their pooled and per-pair metrics equal the corresponding final multitask seed 6140 metrics.

Data v1.1 has 22,929 sequences, including 2,148 test sequences, split by record. The four relabeled pairs use the new LLM version. LID groups are script_rule (6) and llm (8), with no Lingua group. The current task does not change these assignments.

The causal encoder reads through subword x_t and predicts whether x_(t+1) changes language. `position` is the original zero-based subword index, without CLS. `max_len=128` retains up to 126 raw subwords plus CLS/SEP. Final-token, UNKNOWN-adjacent, padding, and special-token targets are excluded. Punctuation uses the existing `inherit_previous` label policy. A punctuation mark is not itself automatically a language switch.

We call the official `evaluate.py` adapter and frozen `score_group()` scorer. Switch F1 is **positive-class F1**, 2TP/(2TP+FP+FN), not macro F1 or the duration metric. FPR=FP/(FP+TN), FNR=FN/(TP+FN), prevalence=(TP+FN)/N. The official convention returns zero precision/recall/F1 for an undefined denominator; FPR/FNR and direction recall are blank when undefined. Always inspect support: an empty category is not evidence of poor performance.

Each run uses its saved validation-selected threshold. The same value must occur in `threshold.json`, test metadata, and official metrics. The script checks binary predictions against probabilities, IDs, split membership, every gold label, tokenizer hash, full data SHA-256, duplicate positions, exact retained-position coverage, and pooled/per-pair official counts. All 12 final runs and both historical runs passed. There are 55,666 mBERT and 49,361 XLM-R valid test positions, with 3,674 and 3,698 gold switches respectively; no valid labels were lost to truncation. Different tokenizers can produce different label counts. Per-head checkpoint outputs are not separate switch experiments and are excluded.

Seed summaries use the arithmetic mean of separately scored runs and sample SD (ddof=1). The seeds reuse the same test set: counts are not multiplied by three, and SD is not a confidence interval over new sentences.

## Difficult language pairs

The following table uses mBERT multitask final test results. Percentage uncertainty is sample SD across three seeds. Complete counts, including TP/FP/FN/TN and predicted switches for every run and pair, are in `results/language_pair_metrics.csv`. All four model groups are in `language_pair_summary.csv`.

| Pair | Positions | Gold switches | Prevalence | Precision | Recall | Switch F1 |
| --- | --- | --- | --- | --- | --- | --- |
| yue | 5118 | 269 | 5.26% | 50.76% ± 3.12% | 50.93% ± 1.97% | 50.76% ± 0.76% |
| ph | 4308 | 580 | 13.46% | 48.37% ± 2.68% | 65.34% ± 1.86% | 55.53% ± 1.13% |
| ms | 3484 | 260 | 7.46% | 59.10% ± 3.21% | 59.87% ± 1.18% | 59.44% ± 1.33% |
| Other 11 pairs | 42756 | 2565 | 6.00% | 66.24% ± 1.91% | 69.42% ± 1.50% | 67.77% ± 0.32% |
| Overall | 55666 | 3674 | 6.60% | 61.21% ± 2.14% | 66.75% ± 1.55% | 63.83% ± 0.49% |


- **yue:** both precision and recall are low. Average FP=134 and FN=132. This is not simply a recall-only problem.
- **ph:** false alarms are especially prominent: average FP=407 versus FN=201, precision 48.37%, and FPR 10.92%. Gold switch prevalence is 13.46%, higher than yue (5.26%) and ms (7.46%). Frequent mixing does not make exact boundary prediction easy.
- **ms:** average FP=108.33 and FN=104.33; precision and recall are both around 60%.

Training support is 2,104 sequences / 2,504 valid switches for yue, 1,210 / 3,808 for ph, and 1,279 / 2,336 for ms (mBERT, retained positions). These counts do not support a simple claim that all three have fewer training examples. All pairs are imbalanced toward no-switch; prevalence alone does not establish why performance differs. Compare `data_support.csv` with the other pairs before making a data-size explanation. Observed associations are not causal effects.

## False positives, false negatives, and example review

`error_categories.csv` describes **all errors**, with separate denominators for FP and FN in each run/pair. Automatic categories overlap: immediately preceding punctuation; a digit in the current token; fewer than five observed subwords; at least two prior gold switches; current/next WordPiece continuation; and an adjacent gold English run of 1–2 versus 3+ subwords. Next-token continuation and English-run lengths use future gold information only for diagnosis and are named `hindsight`; none is fed to the model. WordPiece continuation flags are specific to mBERT, not an equivalent XLM-R segmentation measure. A short subword run is not necessarily a single word, and a digit is not automatically a named entity.

The script samples five FP and five FN positions per focus pair per run, sorting IDs/positions first and using a fixed seeded RNG (`6140:run:pair:error`). `review_sample.csv` contains 420 candidate positions across 14 runs. Samples can overlap across runs, and several positions can come from one record. They are not 420 independent examples.

**Thirty historical mBERT seed 6140 positions were manually reviewed**, five FP and five FN for each focus pair. `reviewed_examples.csv` records these exact IDs, positions, interpretations and review status; `review_category_counts.csv` uses five as each pair/error denominator. This error-pattern review is separate from the team's label-quality audit. Only these 30 positions are included in the qualitative findings; the other positions are a candidate review pool. The qualitative labels were created during inspection, not predetermined ground truth; no formal agreement or prevalence estimate is claimed.

Observed examples include:

- Four of five sampled yue FN positions occur at apparent name/title/brand boundaries. One pair of sampled positions belongs to the same sentence. This is a small, dependent sample, not evidence that most yue errors concern names.
- Three of five sampled yue FP positions follow punctuation but keep the same gold language. One other FP lies inside an English WordPiece-split word.
- Two sampled FP cases (one ms, one ph) predict a switch one token before inherited punctuation; the gold switch occurs after that punctuation. Exact-position evaluation correctly treats this as an error.
- Sampled ph errors also include English lexical insertions and native phrase continuations. Whether a word is an established loanword cannot be decided from these flags. Interpretations of names, ambiguous words and loanwords follow the review notes; error categories alone do not establish incorrect gold labels.

Only identifiers and abstract descriptions are saved. No dataset sentences or original token strings are published. The review can generate hypotheses about insufficient prefix context, but it cannot prove that more context would fix a prediction.

## Punctuation cues

Use the official `boundary_kind(text, offsets, t)`: inspect only the last non-space character already observed through x_t. Sentence endings are `. ! ? 。 ！ ？ ؟ । ॥ …`; other punctuation combines the official clause-separator and Unicode punctuation groups. The groups partition valid positions; `unclassified` is retained even when empty. This is an immediate-boundary cue, **not** “any punctuation anywhere in the prefix,” a syntactic sentence label, or sequence-level `cs_type`.

| Pair | No punctuation: gold / recall | Sentence-ending: gold / recall | Other punctuation: gold / recall |
| --- | --- | --- | --- |
| yue | 143 / 24.24% | 57 / 97.08% | 69 / 68.12% |
| ph | 475 / 61.82% | 21 / 82.54% | 84 / 80.95% |
| ms | 143 / 31.00% | 54 / 93.83% | 63 / 96.30% |
| Overall | 1884 / 41.67% | 631 / 98.10% | 1159 / 90.45% |


These are three-seed mean recalls. Supports are identical across seeds. Mean mBERT recall is 41.67% without punctuation, 98.10% after sentence endings, and 90.45% after other punctuation. Boundaries without punctuation account for 89.96% of mean missed switches (1,099 of 1,221.67), but they also contain 1,884 of 3,674 gold switches. The conditional recall comparison is more informative than the FN share alone. Full precision/F1/FPR/FNR and support are in `punctuation_analysis.csv`; all-model means/SD are in `punctuation_summary.csv`.

This association does not show that punctuation causes success: punctuation groups differ in switch prevalence and language context. The team's inter/intra boundary proxy additionally skips closing quotes/brackets and has a slightly different punctuation set, so its counts need not equal ours. We reuse the official evaluation rule and focus on pair-specific FP/FN, rather than rerunning the team's `cs_type` experiment.

## Switching direction

Direction is determined from the two adjacent **gold effective language IDs**, after the neutral policy. All gold switches in the evaluated runs are binary English↔pair-language transitions. “Original” means the non-English language in the pair, not an independently identified dominant language of each sentence.

| Pair | Into English: gold / recall | Back to original: gold / recall |
| --- | --- | --- |
| yue | 178 / 45.69% | 91 / 61.17% |
| ph | 351 / 70.09% | 229 / 58.08% |
| ms | 179 / 56.61% | 81 / 67.08% |
| Overall | 2634 / 68.55% | 1040 / 62.18% |


mBERT multitask return recall exceeds into-English recall for yue and ms, but the pattern reverses for ph and overall. XLM-R multitask gives the same sign in these three focus pairs. It is not universal across objectives: mBERT switch-only has ms recall 62.94% into English versus 60.91% back. See `direction_summary.csv` for all pairs, both backbones, both objectives and sample SD.

We report gold-direction recall, TP and FN. The model has a binary switch head, not a language-direction head. Direction-specific precision would require assigning directions to false positives using oracle current-language labels; that would be a different, oracle-conditioned diagnostic, not a measured deployed prediction capability. We therefore do not report a direction F1. Differences in punctuation mix, English-segment lengths and prefix context remain possible confounders, not established explanations.

## Model-specific error patterns

The same focus pairs remain relatively difficult in all four final groups. `model_comparison.csv` reports matched-seed switch-only minus multitask differences in FP, FN, precision, recall and F1. On ph, switch-only reduces mean FP by 108.67 for mBERT and 120.67 for XLM-R, while mean FN increases by 6.67 and 22.67. Thus better F1 does not imply fewer errors of every type. These are comparisons of complete validation-selected systems; threshold changes can contribute to the observed trade-off, so it cannot be attributed to the training objective alone.

Within a tokenizer, predictions are matched by sequence ID and subword index. Across tokenizers we require a unique common observed character end, the same next-token character start, identical text hash, current/next gold languages, and gold switch target. Ambiguous duplicate keys and incompatible keys are excluded. `matched_errors.csv` reports supports and exclusions. There are 44,766 compatible boundaries, covering 80.42% of mBERT and 90.69% of XLM-R positions, including 3,674 shared gold switches. XLM-R's other 24 gold switches are outside this comparison. The mean multitask cross-backbone FN Jaccard is 71.52% over three matched seeds (intersection of FN sets divided by their union). This shows substantial shared difficulty on the matched subset, not equivalence across all subwords.

## Relationship to label quality

The separate [label-quality review](../label_quality/README.md) inspected 80 sequences and 1,446 whitespace words across eight LLM pairs. It found one clear word error (0.07%). Its 18/171 name-related “artificial switches” (10.5%) describe sensitivity to an alternative all-names-neutral policy, **not 18 incorrect labels under the agreed written-form policy**. Most were in vi and hi; ph had 0/42 and ms 1/14 reviewed switches. These small samples provide little support for blaming widespread annotation errors for ph/ms performance gaps; they cannot rule out errors elsewhere. yue was not part of that eight-pair review. We do not relabel or duplicate that audit.

## Main findings and limitations

1. ph mainly exposes a precision problem; yue and ms have both precision and recall limitations.
2. Missing punctuation cues are associated with lower recall, especially in yue/ms.
3. Directional asymmetry depends on pair and model objective; “return is always easier” is unsupported.
4. Switch-only improves some error types while worsening others, and the backbones share many missed boundaries.

Three training seeds are not three test sets; SD measures seed variation only. Test diagnostics are descriptive and must not be used to retune the reported test threshold. The manually reviewed qualitative sample is small and does not establish population-level error frequencies. English run length is measured in subwords and differs across tokenizers. We did not run a punctuation-removal intervention, syntax annotation, or causal ablation. Model outputs do not identify the speaker's intention. Synthetic demo inference was not run: the local Mac checkpoint has `max_len=256` and no saved validation threshold, so it was not substituted for the evaluated checkpoints. The team's compatible checkpoint archive is in Drive; optional illustrative demo commands are below. This does not affect any reported prediction-based result.

## Outputs

- `error_analysis.py`: aligned scoring, diagnostics, sampling, matched errors and input checks.
- `results/*.csv`: complete per-run counts, three-seed summaries, error categories, sampled/reviewed IDs and matched comparisons.
- `results/validation_audit.json`: prediction/data hashes and passed alignment/coverage records.
- `figures/01_difficult_pairs.png` through `05_model_error_changes.png`: 220-dpi plots.
- `REPORT.md`: report-ready Results and Error Analysis section.
- `test_error_analysis.py`: alignment, threshold, masking, coverage, undefined denominator and no-future-punctuation checks.

## Reproduction

From the repository root, with Python 3.9+ (`numpy` and `matplotlib` for plots). Unpack formal data and predictions to private directories **outside Git**. Point `--predictions-root` at a directory containing the 12 run-ID subdirectories; nested ZIP roots are supported. Both tokenizer splits must be the formal shared split.

```bash
python3 project_update_2/error_analysis/error_analysis.py \
  --mbert-data /PRIVATE/data-v1.1/mbert/combined/labeled_tokens.jsonl \
  --xlmr-data /PRIVATE/data-v1.1/xlmr/combined/labeled_tokens.jsonl \
  --splits /PRIVATE/data-v1.1/mbert/combined/splits.jsonl \
  --predictions-root /PRIVATE/final_runs_predictions_shaoyu
python3 project_update_2/error_analysis/review_sample.py
python3 project_update_2/error_analysis/plot_results.py
python3 project_update_2/error_analysis/write_report.py
python3 project_update_2/error_analysis/verify_outputs.py
python3 -m unittest discover -s project_update_2/error_analysis -p 'test_*.py'
```

The historical qualitative sample has a checked key manifest; changing its selection requires a new review. No training or prediction regeneration is needed. Missing predictions still permit official aggregate summaries, but missing fine-grained results must never be presented as measured.

Optional synthetic illustration, only after obtaining the matching team's `best.pt`, config and threshold under the original run name:

```bash
python project_update_2/demo.py --run /PRIVATE/mbert_v1.1_s6140_20261113-1805 \
  --text '我聽日去 gym 然後返屋企' \
  --text 'Saya mahu pergi to the gym kemudian pulang.' \
  --text 'Gusto kong pumunta to the gym pagkatapos umuwi.'
```

These texts are newly written illustrations, not corpus sentences or empirical direction evidence. They have not been run here. Do not report model probabilities for them without executing the demo with the matching checkpoint.
