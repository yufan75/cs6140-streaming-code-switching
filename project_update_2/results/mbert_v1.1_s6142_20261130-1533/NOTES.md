# mbert_v1.1_s6142_20261130-1533

- Backbone `mbert`, data-v1.1 (14 pairs), seed 6142, `--max-len 128`, λ1 = λ2 = 1; all other settings default (see `config.json`).
- Training code: commit `5cc1e23` plus the per-head checkpoint change in this PR.
- `best.pt`: best validation switch F1, epoch 3. `best_dur.pt`: best validation duration accuracy, epoch 3.
- Threshold 0.32 chosen on validation by `predict.py --tune-threshold`; test was run once with it.
- `metrics_<split>.json`: `evaluate.py --split <split> --data <local labeled_tokens.jsonl>`. `metrics_<split>_perhead.json`: the same with `predict.py --dur-checkpoint best_dur.pt` and `evaluate.py --suffix _perhead` (switch outputs from best.pt, duration outputs from best_dur.pt).
- Not in this repo (size): the per-position `predictions_*.jsonl` files and the checkpoints. They are on the team's private Google Drive (`final_runs_predictions_shaoyu.zip`). The `predictions_*_meta.json` files are here.
