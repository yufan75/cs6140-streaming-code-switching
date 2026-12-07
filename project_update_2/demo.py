#!/usr/bin/env python3
"""Streaming demo and latency benchmark for the dual-head causal model.

Streaming demo (needs a trained run folder with best.pt):
  The text is tokenized, then the subwords arrive one at a time. After each new
  subword x_t the model reads only the prefix [CLS] x_1..x_t and predicts
    - p_switch: probability that x_{t+1} is in a different language from x_t;
    - if p_switch >= the run's validation threshold: the length bin of the new
      segment (S = 1-2, M = 3-6, L = 7+ subwords).
  At the end, one full-sentence forward pass is compared with the step-by-step
  outputs. With the causal mask they must match, which shows that no prediction
  used future subwords.

  python project_update_2/demo.py --run project_update_2/checkpoints/mbert_v1.1_s6140_20261113-1805 --examples
  python project_update_2/demo.py --run <run folder> --text "我今天下午要去 gym 然後晚上有 meeting"
  python project_update_2/demo.py --run <run folder> --interactive   # type sentences, empty line quits
  (web page version for a live demo: demo_app.py)

Latency benchmark (random token IDs, no text; speed does not depend on trained weights):
  Times one streaming step = one forward pass over a prefix of L subwords.
  python project_update_2/demo.py --bench --backbone mbert --device cuda
  python project_update_2/demo.py --bench --run <run folder> --device cpu

The run folder needs best.pt. The threshold is read from threshold.json in the run
folder, or else from project_update_2/results/<run name>/threshold.json.
Each step re-reads the whole prefix (no key/value cache), as in training.
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'project_update_1'))
from model import BACKBONES, DualHeadModel  # noqa: E402
from pipeline import tree_hash  # noqa: E402

# Frozen tokenizer revisions (project_update_1/assets/<backbone>/tokenizer_manifest.json)
REVISIONS = {'mbert': '3f076fdb1ab68d5b2880cb87a0886f315b8146f8',
             'xlmr': 'e73636d4f797dec63c3081bb6ed5c7b0bb3f2089'}
DURATION = ['S (1-2)', 'M (3-6)', 'L (7+)']
# Sentences written for this demo; they are not from SwitchLingua.
EXAMPLES = [
    '我今天下午要去 gym 然後晚上有一個 meeting 要開',
    'Vamos a la playa this weekend con mis amigos',
    '明日の presentation の slides はもう ready です',
    '오늘 meeting 끝나고 같이 lunch 먹을래요',
    '我聽日要 present 個 project 好緊張',
    'Hôm nay mình có một cái deadline rất gấp nên không đi được',
    'Je suis trop fatigué, I need a nap before my next class',
    'Ich habe heute keine Zeit weil ich noch ein paar emails schreiben muss',
    'Сегодня у меня был очень busy день на работе',
    'Mamaya na lang tayo mag-usap kasi may meeting pa ako',
]


def load_tokenizer(backbone, expected_sha=None):
    """Local frozen copy if present (checked by hash), else the pinned Hugging Face revision."""
    local = HERE.parent / 'project_update_1' / 'assets' / backbone / 'tokenizer'
    if local.is_dir():
        if expected_sha and tree_hash(local) != expected_sha:
            raise SystemExit(f'{local} does not match the tokenizer hash stored in the checkpoint')
        return AutoTokenizer.from_pretrained(str(local)), f'local frozen copy ({local})'
    return (AutoTokenizer.from_pretrained(BACKBONES[backbone], revision=REVISIONS[backbone]),
            f'{BACKBONES[backbone]} @ {REVISIONS[backbone][:7]}')


def load_run(run):
    run = Path(run)
    ckpt = torch.load(run / 'best.pt', map_location='cpu', weights_only=False)
    cfg = ckpt['config']
    for f in (run / 'threshold.json', HERE / 'results' / run.name / 'threshold.json'):
        if f.exists():
            threshold = json.loads(f.read_text(encoding='utf-8'))['threshold']
            break
    else:
        raise SystemExit(f'no threshold.json for {run.name}')
    model = DualHeadModel(cfg['backbone'], dropout=0.0)
    model.load_state_dict(ckpt['model'])
    return model, cfg, threshold


def sync(device):
    if device == 'cuda':
        torch.cuda.synchronize()


@torch.no_grad()
def step(model, ids, device):
    """One streaming step: forward pass over the prefix, outputs at the last position."""
    x = torch.tensor([ids], device=device)
    sw, dur = model(x, torch.ones_like(x))
    return torch.softmax(sw[0, -1], -1)[1].item(), torch.softmax(dur[0, -1], -1).tolist()


def stream(model, tok, text, threshold, device, max_len):
    ids = tok(text, add_special_tokens=False)['input_ids'][:max_len - 2]
    tokens = tok.convert_ids_to_tokens(ids)
    print(f'\nInput: {text}\n{len(ids)} subwords. A row is printed after each subword arrives.\n')
    print(f"{'t':>3}  {'subword':<14} {'p_switch':>8}  prediction for the next subword   {'ms':>6}")
    step(model, [tok.cls_token_id] + ids[:1], device)  # warm-up, not timed
    probs, times = [], []
    for t in range(len(ids)):
        sync(device)
        t0 = time.perf_counter()
        p, pd = step(model, [tok.cls_token_id] + ids[:t + 1], device)
        sync(device)
        times.append(1000 * (time.perf_counter() - t0))
        probs.append(p)
        if p >= threshold:
            k = max(range(3), key=lambda i: pd[i])
            pred = f'SWITCH, {DURATION[k]} p={pd[k]:.2f}'
        else:
            pred = '-'
        print(f'{t + 1:>3}  {tokens[t]:<14} {p:8.3f}  {pred:<32} {times[-1]:6.1f}')

    # Full-sentence pass: same outputs if the model never looks ahead.
    with torch.no_grad():
        x = torch.tensor([[tok.cls_token_id] + ids + [tok.sep_token_id]], device=device)
        sw, _ = model(x, torch.ones_like(x))
        full = torch.softmax(sw[0, 1:len(ids) + 1], -1)[:, 1].tolist()
    diff = max(abs(a - b) for a, b in zip(probs, full))
    print(f'\nthreshold = {threshold}; mean step latency {statistics.mean(times):.1f} ms '
          f'(max {max(times):.1f} ms) on {device}')
    print(f'step-by-step vs full-sentence p_switch: max |difference| = {diff:.2e} '
          f'({"no look-ahead" if diff < 1e-4 else "CHECK: outputs differ"})')


def bench(model, tok, device, lengths, repeats):
    """Latency of one streaming step for prefixes of L subwords (random IDs)."""
    g = torch.Generator().manual_seed(6140)
    specials = set(tok.all_special_ids)
    print(f'\nLatency of one streaming step on {device}'
          f'{" (" + torch.cuda.get_device_name() + ")" if device == "cuda" else ""}, '
          f'{repeats} repeats per length, batch size 1, float32\n')
    print(f"{'prefix L':>8}  {'mean ms':>8}  {'p50 ms':>8}  {'p95 ms':>8}")
    rows = []
    for L in lengths:
        ids = torch.randint(1000, tok.vocab_size, (L,), generator=g).tolist()
        ids = [i if i not in specials else 1000 for i in ids]
        for _ in range(5):  # warm-up
            step(model, [tok.cls_token_id] + ids, device)
        ts = []
        for _ in range(repeats):
            sync(device)
            t0 = time.perf_counter()
            step(model, [tok.cls_token_id] + ids, device)
            sync(device)
            ts.append(1000 * (time.perf_counter() - t0))
        ts.sort()
        r = {'prefix_len': L, 'mean_ms': statistics.mean(ts), 'p50_ms': ts[len(ts) // 2],
             'p95_ms': ts[min(len(ts) - 1, int(0.95 * len(ts)))]}
        rows.append(r)
        print(f"{L:>8}  {r['mean_ms']:8.2f}  {r['p50_ms']:8.2f}  {r['p95_ms']:8.2f}")
    return rows


def main():
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except AttributeError:
        pass
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--run', help='run folder with best.pt')
    p.add_argument('--text', action='append', help='a sentence to stream (repeatable)')
    p.add_argument('--examples', action='store_true', help='stream the built-in example sentences')
    p.add_argument('--interactive', action='store_true',
                   help='load the model once, then stream each line you type (empty line quits)')
    p.add_argument('--bench', action='store_true', help='run the latency benchmark')
    p.add_argument('--backbone', choices=sorted(BACKBONES), help='--bench without --run')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--lengths', type=int, nargs='+', default=[16, 32, 64, 126])
    p.add_argument('--repeats', type=int, default=100)
    p.add_argument('--bench-out', help='write the benchmark rows to this JSON file')
    a = p.parse_args()

    if a.run:
        model, cfg, threshold = load_run(a.run)
        backbone, max_len, sha = cfg['backbone'], cfg['max_len'], cfg.get('tokenizer_sha256')
        weights = f'trained run {Path(a.run).name}'
    elif a.bench and a.backbone:
        model, backbone, max_len, sha = DualHeadModel(a.backbone, dropout=0.0), a.backbone, 128, None
        weights = 'pretrained encoder + untrained heads (speed only)'
    else:
        raise SystemExit('give --run, or --bench --backbone {mbert,xlmr}')
    if max(a.lengths) > max_len - 2:
        raise SystemExit(f'--lengths must be <= {max_len - 2} (max_len {max_len} minus CLS and SEP)')
    tok, tok_src = load_tokenizer(backbone, sha)
    model.eval().to(a.device)
    print(f'model: {backbone}, {weights}\ntokenizer: {tok_src}')

    texts = (a.text or []) + (EXAMPLES if a.examples else [])
    if texts and not a.run:
        raise SystemExit('the streaming demo needs a trained --run')
    for text in texts:
        stream(model, tok, text, threshold, a.device, max_len)
    if a.interactive:
        if not a.run:
            raise SystemExit('--interactive needs a trained --run')
        while True:
            try:
                text = input('\nType a sentence (empty line quits): ').strip()
            except EOFError:
                break
            if not text:
                break
            stream(model, tok, text, threshold, a.device, max_len)
    if a.bench:
        rows = bench(model, tok, a.device, a.lengths, a.repeats)
        if a.bench_out:
            info = {'backbone': backbone, 'weights': weights, 'device': a.device,
                    'gpu': torch.cuda.get_device_name() if a.device == 'cuda' else None,
                    'torch': torch.__version__, 'repeats': a.repeats, 'dtype': 'float32',
                    'batch_size': 1, 'kv_cache': False, 'rows': rows}
            Path(a.bench_out).write_text(json.dumps(info, indent=2) + '\n', encoding='utf-8')
    if not texts and not a.bench and not a.interactive:
        raise SystemExit('nothing to do: give --text, --examples, --interactive or --bench')


if __name__ == '__main__':
    main()
