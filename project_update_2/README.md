# Project Update 2 and Final — Dual-head causal model

Code, text-free data files and results for the dual-head causal model: the Update 2 runs
(Experiment A) and the Final runs (multi-seed, switch-only ablation, analyses, streaming demo).
For the Final, start at [Final](#final).

Data: [`DATA_V1.1.md`](DATA_V1.1.md) defines data-v1.1 (frozen mBERT and XLM-R tokenizers, re-tokenization, split, where every file is). [`RELABEL_V1_1.md`](RELABEL_V1_1.md) records the Claude relabeling of fr/de/it/philippines; [`data_v1.1_stats.md`](data_v1.1_stats.md) is the statistics table.

## Architecture

![Dual-head causal model](figures/architecture_dual_head.svg)

A shared mBERT or XLM-R backbone runs with a causal mask (`is_decoder=True`), so the output at token t uses only x_1..x_t.
Two linear heads read the same hidden state h_t: the switch head (768 → 2) and the duration head (768 → 3).
The loss is `L_total = λ1·L_sw + λ2·L_dur`; `L_dur` uses `ignore_index=-1`, so it counts only at true switch positions.
Code: [`model.py`](model.py), [`losses.py`](losses.py). Checks: [`tests/check_causality.py`](tests/check_causality.py), [`tests/check_grad_flow.py`](tests/check_grad_flow.py).

## Contents

| Path | What it is |
|---|---|
| `DATA_V1.1.md`, `RELABEL_V1_1.md` | How data-v1.1 was built; how fr/de/it/philippines were relabeled |
| `IO_STANDARD.md` | What every run writes (`config.json`, `train_log.jsonl`, predictions, metrics) |
| `data.py`, `model.py`, `losses.py` | Collator, dual-head causal model, multitask loss (`ignore_index=-1`) |
| `train.py`, `predict.py`, `evaluate.py` | Training, prediction + threshold tuning, scoring |
| `provenance.py` | Tokenizer/backbone guard and run provenance fields |
| `tests/` | Sanity checks: collator alignment, causality, gradient flow |
| `data_v1.1/` | Text-free data files: per-pair stats and manifests, the shared split |
| `results/<run_id>/` | Every run's config, logs and metrics (no checkpoints, no text). Update 2 runs also have the per-position predictions; Final runs (`*_20261130-*`) do not (see [Final runs](#final-runs-3-seeds--switch-only-ablation)) |
| `figures/` | Architecture diagram, convergence curves, per-pair F1 charts |
| `aggregate_seeds.py` | Final: mean ± std over seeds → `results/final_summary_{test,validation}.{md,json}` |
| `inter_intra/` | Final: switch prediction by SwitchLingua `cs_type` (inter / intra / tag) and by punctuation before the switch |
| `label_quality/` | Final: human spot check of the LLM language labels (ids and counts only) |
| `error_analysis/` | Final: error patterns by language pair, switch direction and shared errors between models |
| `demo.py` | Final: streaming demo and latency benchmark → `results/latency/` |
| `demo_app.py`, `start_demo.bat`, `requirements_demo.txt` | Final: the same demo as a local web page, for the live presentation |
| `runs/`, `checkpoints/` | Local only, ignored by Git: predictions and `best.pt` files from the team Drive |

## Reproduce Experiment A

The labeled data contains SwitchLingua sentences, so it is not in this repository.
Rebuild it with `DATA_V1.1.md` (or use the team's private copy); `D` below is that folder.

```bash
python -m venv .venv-train && source .venv-train/bin/activate
pip install -r project_update_2/requirements_train.txt   # CUDA build; on CPU, install the same versions without "+cu134"

# 1. Check the frozen tokenizers (must print PASS)
python project_update_2/prepare_tokenizer_v1_1.py --backbone mbert
python project_update_2/prepare_tokenizer_v1_1.py --backbone xlmr

# 2. Train (repeat with --backbone xlmr and the xlmr data)
python project_update_2/train.py --backbone mbert \
    --data D/mbert/combined/labeled_tokens.jsonl \
    --splits project_update_2/data_v1.1/mbert/combined/splits.jsonl \
    --data-tag data-v1.1 --max-len 128 --out project_update_2/runs/<run_id>

# 3. Pick the threshold on validation, then run test once with that threshold
python project_update_2/predict.py --run project_update_2/runs/<run_id> \
    --data D/mbert/combined/labeled_tokens.jsonl \
    --splits project_update_2/data_v1.1/mbert/combined/splits.jsonl \
    --split validation --tune-threshold
python project_update_2/predict.py --run project_update_2/runs/<run_id> \
    --data D/mbert/combined/labeled_tokens.jsonl \
    --splits project_update_2/data_v1.1/mbert/combined/splits.jsonl \
    --split test

# 4. Score (same scorer as the logistic regression baseline)
python project_update_2/evaluate.py --run project_update_2/runs/<run_id> \
    --split validation --data D/mbert/combined/labeled_tokens.jsonl
```

## Update 2 results (pooled switch F1)

| Model | Validation | Test |
|---|---|---|
| LR baseline (enhanced) | 59.55% | 59.77% |
| mBERT | 64.49% | 64.14% |
| XLM-R | 63.95% | 64.36% |

Thresholds are chosen on validation only (LR 0.25, mBERT 0.34, XLM-R 0.35); test was run once.
Full metrics: `results/<run_id>/metrics_validation.json` and `metrics_test.json`.

<a id="final"></a>
## Final

### Final runs: 3 seeds × switch-only ablation

12 runs in `results/*_20261130-*`: mBERT and XLM-R × seeds 6140 / 6141 / 6142 × multitask
(λ2 = 1) and switch-only (λ2 = 0, folders ending in `_swonly`). All other settings are the
Update 2 settings. Each run chose its own threshold on validation; test was run once per run.
The seed-6140 multitask runs reproduce the Update 2 runs (same training loss at all 4,652 steps
and the same test F1). Each run folder has a `NOTES.md`.

The per-position `predictions_*.jsonl` files (419 MB) and the checkpoints are not in Git.
On the team's private Drive: the Final predictions in `final_runs_predictions_shaoyu.zip`
(no checkpoints), and the two Update 2 checkpoints (`best.pt`) in `update2_checkpoints_shaoyu.zip`.
Unzip them into `project_update_2/runs/` and `project_update_2/checkpoints/` (both ignored by Git).

```bash
# Train one run (repeat for seeds 6140 6141 6142; add --lambda-dur 0 for switch-only)
python project_update_2/train.py --backbone mbert --seed 6141 \
    --data D/mbert/combined/labeled_tokens.jsonl \
    --splits project_update_2/data_v1.1/mbert/combined/splits.jsonl \
    --data-tag data-v1.1 --max-len 128 --out project_update_2/runs/<run_id>
# Predict and score as in Experiment A (steps 3 and 4). Then aggregate the 12 runs:
python project_update_2/aggregate_seeds.py
```

`aggregate_seeds.py` reads only the committed `metrics_*.json` and `config.json` files, so it runs
without the Drive files. It groups runs by `config.json` (backbone, `lambda_dur`) and stops if the
runs in a group differ in anything but the seed. Std is the sample std over seeds (ddof = 1); this
is not the σ of per-pair F1 (ddof = 0) inside each metrics file.

Test, mean ± std over 3 seeds (from [`results/final_summary_test.md`](results/final_summary_test.md),
which also has per-pair F1 and the differences; validation: [`results/final_summary_validation.md`](results/final_summary_validation.md)):

| Model | Switch F1 | Dur. acc | Dur. macro F1 | Joint macro F1 | σ (14 pairs) |
|---|---|---|---|---|---|
| mBERT multitask | 63.83 ± 0.49 | 58.30 ± 0.55 | 57.00 ± 0.70 | 35.12 ± 0.17 | 0.074 ± 0.001 |
| mBERT switch-only | 66.38 ± 0.21 | — | — | — | 0.070 ± 0.002 |
| XLM-R multitask | 64.32 ± 0.13 | 58.68 ± 0.63 | 57.65 ± 0.55 | 36.89 ± 0.56 | 0.072 ± 0.004 |
| XLM-R switch-only | 66.38 ± 0.29 | — | — | — | 0.071 ± 0.006 |

Switch-only runs do not train the duration head, so their duration columns are empty.

### Inter- vs intra-sentential switching

[`inter_intra/`](inter_intra/) scores the Final predictions by SwitchLingua's `cs_type`
(main definition, one label per sequence) and, as a cross-check, by the punctuation before the
switch. Definitions, results, findings, limitations and commands:
[`inter_intra/README.md`](inter_intra/README.md).

### Label quality

[`label_quality/`](label_quality/) is a human spot check of the LLM language labels
(8 pairs, 80 sequences, 1,446 words). The filled-in word table contains dataset text and is not
in Git. Summary: [`label_quality/spot_check_summary.md`](label_quality/spot_check_summary.md).

### Streaming demo and latency

[`demo.py`](demo.py) feeds a sentence to a trained run one subword at a time. After each subword it
prints p_switch for the next subword and, when p_switch is at or above the run's validation
threshold, the predicted length bin of the new segment (S = 1–2, M = 3–6, L = 7+ subwords).
Each step reads only the prefix. At the end, one full-sentence pass is compared with the
step-by-step outputs; with the causal mask they match (max difference at most 5e-7 on the 10
examples, for both backbones: floating-point rounding).
The built-in examples were written for the demo and are not from SwitchLingua.

For a live demo, [`demo_app.py`](demo_app.py) shows the same thing on a local web page
(http://127.0.0.1:7860). Pick one of the 4 example sentences (zh, es, ja and ko with English; the first four of
`demo.py`'s 10, written for the demo; none appears in data-v1.1) and press Stream: mBERT and XLM-R read it side by side,
one subword at a time, shaded by p_switch, with a marker and the length bin at each predicted
switch. Clear stops the stream and empties the page. The models get the raw text only.
After the stream, the page scores both models against an answer key: a hand-made word-level
language labeling of each example, turned into subword labels with the same pipeline functions
and policies as data-v1.1 (`align` + `labels`, `inherit_previous`, `observed`). It shows caught /
missed / false-alarm switches and correct lengths side by side, next to each model's test-set
switch F1; one sentence has too few switches to rank the models. Each step's model time is
measured after one untimed pass, because the GPU clocks down during the viewing pause.
Install `requirements_demo.txt` first. On Windows, `start_demo.bat` starts it offline
(`HF_HUB_OFFLINE=1`) and opens the browser.

```bash
pip install -r project_update_2/requirements_demo.txt
python project_update_2/demo_app.py          # web page; uses the two checkpoints below by default
python project_update_2/demo.py --run project_update_2/checkpoints/<run_id> --examples
python project_update_2/demo.py --run project_update_2/checkpoints/<run_id> --interactive   # type sentences
python project_update_2/demo.py --run project_update_2/checkpoints/<run_id> --text "your sentence"
# Latency: one streaming step = one forward pass over a prefix of L subwords (random token IDs)
python project_update_2/demo.py --run project_update_2/checkpoints/<run_id> --bench --device cuda \
    --bench-out project_update_2/results/latency/latency_mbert_cuda.json
```

Latency of one step, mean ms over 100 repeats (p95 in [`results/latency/`](results/latency/)).
Batch size 1, float32, no key/value cache (each step runs the model on the whole prefix again).
GPU: NVIDIA GeForce RTX 4060 Laptop; CPU: AMD Ryzen AI 9 HX 370 (same laptop); torch 2.6.0. Checkpoints: the Update 2 runs
`mbert_v1.1_s6140_20261113-1805` and `xlmr_v1.1_s6140_20261113-1823` (reproduced by the Final seed-6140 multitask runs).

| Prefix length L | mBERT GPU | XLM-R GPU | mBERT CPU | XLM-R CPU |
|---|---|---|---|---|
| 16 | 20.7 | 17.5 | 52.6 | 51.1 |
| 32 | 20.5 | 17.1 | 63.5 | 59.3 |
| 64 | 23.9 | 19.2 | 83.9 | 80.8 |
| 126 | 20.9 | 19.3 | 117.9 | 116.3 |

On the GPU the time hardly depends on L (about 17–24 ms; the differences between lengths are within
run-to-run noise on this laptop). On the CPU it grows with L.
