#!/usr/bin/env python3
"""Web page for the live streaming demo (Gradio, runs on this computer only).

Stream runs one example sentence through both models (mBERT and XLM-R) side by side,
one subword at a time. After each subword a model shows p_switch for the boundary to
the next subword; when p_switch >= the run's validation threshold it marks a predicted
switch and the predicted length of the new segment (S = 1-2, M = 3-6, L = 7+ subwords).
The models get the raw text only. The ms shown are the real model time per step; the
pause between steps is only there so the audience can follow (slider). The Pause button
holds the stream between two steps and Resume continues it.

After the stream, the predictions are scored against an answer key: a word-level
language labeling of each example that we made by hand, turned into subword switch and
length labels with the same pipeline functions and policies as data-v1.1 (align +
labels, inherit_previous, observed). The answer key is never given to the models; it
is only used after they have finished, like the test-set labels.

The sentence comes from the example list (written for the demo, not from SwitchLingua);
it cannot be typed in. For other sentences use demo.py --text or --interactive.

  pip install -r project_update_2/requirements_demo.txt
  python project_update_2/demo_app.py            # opens http://127.0.0.1:7860
  python project_update_2/demo_app.py --mbert-run <run folder> --xlmr-run <run folder> --device cpu

Run folders need best.pt (see README, "Streaming demo and latency"). Set
HF_HUB_OFFLINE=1 to make sure nothing is downloaded during the talk
(start_demo.bat does this).
"""
import argparse
import html
import json
import statistics
import sys
import time
from pathlib import Path

import gradio as gr
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from demo import DURATION, EXAMPLES, load_run, load_tokenizer, step  # noqa: E402
from pipeline import align, labels  # noqa: E402  (project_update_1, put on sys.path by demo)

DEFAULT_RUNS = {'mBERT': HERE / 'checkpoints' / 'mbert_v1.1_s6140_20261113-1805',
                'XLM-R': HERE / 'checkpoints' / 'xlmr_v1.1_s6140_20261113-1823'}
MODELS = {}  # name -> dict(model, tok, threshold, max_len, device, run, test)
PAUSED = {}  # browser session -> True while the stream is paused

# Answer key: word-level language of every example (made by hand; spaces and
# punctuation are NEUTRAL and take the language of the word before, as in data-v1.1).
N = 'NEUTRAL'
ANSWER_KEY = {
    '我今天下午要去 gym 然後晚上有一個 meeting 要開':
        [('我今天下午要去', 'zh'), (' ', N), ('gym', 'en'), (' ', N), ('然後晚上有一個', 'zh'),
         (' ', N), ('meeting', 'en'), (' ', N), ('要開', 'zh')],
    'Vamos a la playa this weekend con mis amigos':
        [('Vamos a la playa', 'es'), (' ', N), ('this weekend', 'en'), (' ', N),
         ('con mis amigos', 'es')],
    '明日の presentation の slides はもう ready です':
        [('明日の', 'ja'), (' ', N), ('presentation', 'en'), (' ', N), ('の', 'ja'), (' ', N),
         ('slides', 'en'), (' ', N), ('はもう', 'ja'), (' ', N), ('ready', 'en'), (' ', N),
         ('です', 'ja')],
    '오늘 meeting 끝나고 같이 lunch 먹을래요':
        [('오늘', 'ko'), (' ', N), ('meeting', 'en'), (' ', N), ('끝나고 같이', 'ko'), (' ', N),
         ('lunch', 'en'), (' ', N), ('먹을래요', 'ko')],
    '我聽日要 present 個 project 好緊張':
        [('我聽日要', 'yue'), (' ', N), ('present', 'en'), (' ', N), ('個', 'yue'), (' ', N),
         ('project', 'en'), (' ', N), ('好緊張', 'yue')],
    'Hôm nay mình có một cái deadline rất gấp nên không đi được':
        [('Hôm nay mình có một cái', 'vi'), (' ', N), ('deadline', 'en'), (' ', N),
         ('rất gấp nên không đi được', 'vi')],
    'Je suis trop fatigué, I need a nap before my next class':
        [('Je suis trop fatigué', 'fr'), (', ', N), ('I need a nap before my next class', 'en')],
    'Ich habe heute keine Zeit weil ich noch ein paar emails schreiben muss':
        [('Ich habe heute keine Zeit weil ich noch ein paar', 'de'), (' ', N), ('emails', 'en'),
         (' ', N), ('schreiben muss', 'de')],
    'Сегодня у меня был очень busy день на работе':
        [('Сегодня у меня был очень', 'ru'), (' ', N), ('busy', 'en'), (' ', N),
         ('день на работе', 'ru')],
    'Mamaya na lang tayo mag-usap kasi may meeting pa ako':
        [('Mamaya na lang tayo mag-usap kasi may', 'fil'), (' ', N), ('meeting', 'en'), (' ', N),
         ('pa ako', 'fil')],
}
for _text, _segs in ANSWER_KEY.items():
    assert ''.join(part for part, _ in _segs) == _text, _text
assert set(ANSWER_KEY) == set(EXAMPLES), 'every example needs an answer key'

CSS = """
.cs-wrap {font-family: system-ui, sans-serif; color: #1f2937; background: #ffffff;
          border-radius: 12px; padding: 16px 18px; margin-bottom: 12px;}
.cs-name {font-size: 15px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.05em;
          margin-bottom: 4px;}
.cs-status {font-size: 20px; margin-bottom: 12px; min-height: 1.4em; line-height: 1.3;}
.cs-strip {display: flex; flex-wrap: wrap; align-items: stretch; row-gap: 12px;}
.cs-tok {display: flex; flex-direction: column; align-items: center; justify-content: center;
         border: 1px solid #d1d5db; border-radius: 8px; padding: 6px 10px; min-width: 2.2em;}
.cs-tok .t {font-size: 24px; font-weight: 600; white-space: pre;}
.cs-tok .p {font-size: 14px;}
.cs-tok.now {outline: 3px solid #2563eb;}
.cs-gap {display: flex; flex-direction: column; align-items: center; justify-content: center;
         width: 10px;}
.cs-gap.sw {width: auto; padding: 0 4px;}
.cs-gap .bar {width: 4px; flex: 1; background: #d97706; border-radius: 2px; min-height: 40px;}
.cs-gap .lab {font-size: 14px; font-weight: 700; white-space: nowrap;}
.cs-res {font-family: system-ui, sans-serif; background: #ffffff; border-radius: 12px;
         padding: 16px 18px; margin-bottom: 12px;}
.cs-h {font-size: 19px; font-weight: 800; margin: 0 0 4px 0;}
.cs-note {font-size: 14px; margin: 0 0 12px 0;}
.cs-table {border-collapse: collapse; width: 100%; font-size: 18px;}
.cs-table th {text-align: left; font-size: 14px; text-transform: uppercase; letter-spacing: 0.04em;
              border-bottom: 2px solid #e5e7eb; padding: 6px 10px;}
.cs-table td {border-bottom: 1px solid #e5e7eb; padding: 7px 10px; vertical-align: top;}
.cs-table td.num {font-variant-numeric: tabular-nums;}
.cs-table tr.sep td {border-top: 2px solid #e5e7eb;}
.cs-cols {display: flex; flex-wrap: wrap; gap: 18px;}
.cs-col {flex: 1 1 420px;}
.cs-col .cs-table {font-size: 16px;}
.cs-col .cs-table td {white-space: nowrap;}
.cs-empty {font-size: 16px; padding: 4px 0;}
/* Fixed colors: the white panels keep dark text when the browser uses Gradio's dark theme. */
.cs-wrap, .cs-wrap .cs-status, .cs-wrap .cs-status b, .cs-tok .t, .cs-res, .cs-res td, .cs-res td b,
.cs-h {color: #111827 !important;}
.cs-name, .cs-tok .p {color: #374151 !important;}
.cs-wrap .cs-status b.sw, .cs-gap .lab {color: #b45309 !important;}
.cs-wrap .cs-status b.pause {color: #2563eb !important;}
.cs-wrap .cs-status b.done {color: #15803d !important;}
.cs-res th, .cs-note, .cs-empty {color: #6b7280 !important;}
.cs-res .ok {color: #15803d !important; font-weight: 700;}
.cs-res .bad {color: #b91c1c !important; font-weight: 700;}
.cs-res .warn {color: #b45309 !important; font-weight: 700;}
"""

HELP = """
**What the models get**: the raw sentence only. Each model splits it into its own subwords
and reads them one at a time; at every step it sees only the subwords up to the blue frame.

**Strips (top, one per model)**
- The number under a box is **P(switch next)**: the probability that the *next* subword is in
  the other language. Darker orange = higher.
- An orange marker after a box = **predicted switch** (P ≥ the model's threshold: mBERT 0.34,
  XLM-R 0.35, both chosen on the validation set), with the predicted length of the new segment:
  **S** = 1–2, **M** = 3–6, **L** = 7+ subwords.

**Side-by-side comparison**
- *Model time per step*: real time of one forward pass over everything read so far, measured
  after one untimed pass (the GPU idles and slows down during the viewing pause; the latency
  benchmark warms up the same way). The pause between steps (slider) is only for viewing and is
  not included.
- *Look-ahead check*: after the stream, the whole sentence is run once in one pass. With the
  causal mask the numbers must equal the step-by-step ones; a max difference near 1e-7 is
  floating-point rounding, so no prediction used later subwords.
- *Caught / Missed / False alarms / Length right*: the predictions scored against the answer
  key. One sentence has only a few switches, so these counts cannot rank the models; the
  test-set switch F1 (2,148 sentences, about 3,700 switches) is the real comparison.

**Answer key (bottom, shown only after the stream)**: we labeled the language of every word of
each example by hand, then made subword switch and length labels with the same code and rules
as our dataset. Spaces and punctuation take the language of the word before. Lengths are
counted in each model's own subwords, so the two answer keys can differ. The answer key is
never given to the models.

**Example sentences** were written for this demo and are not from the SwitchLingua dataset.
"""


def load_models(runs, device):
    for name, run in runs.items():
        model, cfg, threshold = load_run(run)
        tok, _ = load_tokenizer(cfg['backbone'], cfg.get('tokenizer_sha256'))
        model.eval().to(device)
        step(model, [tok.cls_token_id, tok.cls_token_id], device)  # warm-up
        test = None
        metrics = HERE / 'results' / Path(run).name / 'metrics_test.json'
        if metrics.exists():
            pooled = json.loads(metrics.read_text(encoding='utf-8'))['pooled']
            test = {'f1': pooled['switch_f1'], 'switches': pooled['gold_switches']}
        MODELS[name] = {'model': model, 'tok': tok, 'threshold': threshold,
                        'max_len': cfg['max_len'], 'device': device, 'run': Path(run).name,
                        'test': test}
        print(f'loaded {name}: {Path(run).name} (threshold {threshold}) on {device}')


def answer_key(tok, text, ids):
    """Subword switch / length labels for an example, made like data-v1.1. None if no key."""
    segs = ANSWER_KEY.get(text)
    if segs is None:
        return None
    chars = [lang for part, lang in segs for _ in part]
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    if enc['input_ids'][:len(ids)] != ids:
        raise RuntimeError('answer key tokenization differs from the streamed one')
    langs, _ = align(text, chars, enc['offset_mapping'], enc['input_ids'], tok.unk_token_id,
                     'inherit_previous')
    sw, dur, lengths, _ = labels(langs, 'observed')
    n = len(ids)
    return {'switch': sw[:n], 'duration': dur[:n], 'length': lengths[:n]}


def score(rows, key, threshold):
    """Compare predictions with the answer key at every scored boundary (label >= 0)."""
    events, tp, fn, fp, len_ok, len_n = [], 0, 0, 0, 0, 0
    for t, r in enumerate(rows):
        y = key['switch'][t]
        if y < 0:
            continue
        pred = r['p'] >= threshold
        if pred and y == 1:
            tp += 1
            right = None
            if key['duration'][t] >= 0:
                len_n += 1
                right = key['duration'][t] == r['k']
                len_ok += int(right)
            events.append(('hit', t, right))
        elif y == 1:
            fn += 1
            events.append(('miss', t, None))
        elif pred:
            fp += 1
            events.append(('false', t, None))
    return {'events': events, 'tp': tp, 'fn': fn, 'fp': fp, 'len_ok': len_ok, 'len_n': len_n}


def color(p):
    """White -> amber background as p_switch goes 0 -> 1."""
    a = min(1.0, max(0.0, p)) * 0.85
    return f'rgba(245, 158, 11, {a:.2f})'


def strip(name, s):
    """One model's moving strip. s: stream state of that model."""
    m, tokens, rows = MODELS[name], s['tokens'], s['rows']
    finished = len(rows) == len(tokens)
    parts = []
    for i, r in enumerate(rows):
        cls = 'cs-tok now' if i == len(rows) - 1 and not finished else 'cs-tok'
        parts.append(f'<div class="{cls}" style="background:{color(r["p"])}">'
                     f'<span class="t">{html.escape(tokens[i])}</span>'
                     f'<span class="p">{r["p"]:.2f}</span></div>')
        if r['p'] >= m['threshold']:
            parts.append(f'<div class="cs-gap sw"><span class="lab">switch</span>'
                         f'<div class="bar"></div><span class="lab">{DURATION[r["k"]][0]}</span></div>')
        else:
            parts.append('<div class="cs-gap"></div>')
    if not rows:
        status = 'Waiting…'
    elif finished:
        status = f'<b class="done">Done</b> · {len(tokens)} subwords'
    else:
        r, t = rows[-1], len(rows) - 1
        status = (f'Step {t + 1}/{len(tokens)} · read <b>{html.escape(tokens[t])}</b> · '
                  f'P(switch next) = <b>{r["p"]:.2f}</b> → ')
        status += (f'<b class="sw">switch next, {DURATION[r["k"]]}</b>' if r['p'] >= m['threshold']
                   else 'no switch')
    if s.get('paused'):
        status += ' · <b class="pause">Paused</b>'
    return (f'<div class="cs-wrap"><div class="cs-name">{html.escape(name)} · threshold '
            f'{m["threshold"]}</div><div class="cs-status">{status}</div>'
            f'<div class="cs-strip">{"".join(parts)}</div></div>')


def strips(state, paused=False):
    return ''.join(strip(name, dict(s, paused=paused)) for name, s in state.items())


def comparison(state, done):
    """Side-by-side table. Answer-key rows stay empty until the stream is done."""
    names = list(state)
    head = ''.join(f'<th>{html.escape(n)}</th>' for n in names)

    def row(label, cells, cls=''):
        return (f'<tr class="{cls}"><td>{label}</td>'
                + ''.join(f'<td class="num">{c}</td>' for c in cells) + '</tr>')

    def per(fn):
        return [fn(name, state[name]) for name in names]

    def ms(name, s):
        t = [r['ms'] for r in s['rows']]
        return (f'{statistics.mean(t):.0f} ms <span class="cs-note">(max {max(t):.0f}, '
                f'on {MODELS[name]["device"].upper()})</span>' if t else '–')

    def check(name, s):
        if s.get('diff') is None:
            return '…'
        ok = s['diff'] < 1e-4
        return (f'<span class="{"ok" if ok else "bad"}">{"Passed" if ok else "CHECK"}</span> '
                f'<span class="cs-note">(max diff {s["diff"]:.0e})</span>')

    def key(fn):
        return per(lambda n, s: fn(s['score']) if done and s.get('score') else '…')

    def test(name, s):
        t = MODELS[name]['test']
        return f'{100 * t["f1"]:.1f}' if t else 'n/a'

    body = ''.join([
        row('Subwords', per(lambda n, s: f'{len(s["rows"])} / {len(s["tokens"])}')),
        row('Predicted switches',
            per(lambda n, s: str(sum(r['p'] >= MODELS[n]['threshold'] for r in s['rows'])))),
        row('Model time per step', per(ms)),
        row('Look-ahead check', per(check)),
        row('Caught / answer-key switches',
            key(lambda c: f'<span class="ok">{c["tp"]}</span> / {c["tp"] + c["fn"]}'), 'sep'),
        row('Missed', key(lambda c: f'<span class="{"bad" if c["fn"] else ""}">{c["fn"]}</span>')),
        row('False alarms', key(lambda c: f'<span class="{"warn" if c["fp"] else ""}">{c["fp"]}</span>')),
        row('Length right (of caught)', key(lambda c: f'{c["len_ok"]} / {c["len_n"]}')),
        row('<b>Test-set switch F1</b> (reference)', per(test), 'sep'),
    ])
    return ('<div class="cs-res"><div class="cs-h">Side-by-side comparison</div>'
            '<div class="cs-note">Rows below the line are scored against the answer key after the '
            'stream. One sentence has only a few switches, so it cannot rank the models; the test-set '
            'F1 (2,148 sentences, about 3,700 switches) does.</div>'
            f'<table class="cs-table"><tr><th></th>{head}</tr>{body}</table></div>')


def answer_key_panel(state):
    cols = []
    for name, s in state.items():
        sc, key, tokens, rows = s.get('score'), s.get('key'), s['tokens'], s['rows']
        if sc is None:
            continue
        lines = []
        for kind, t, right in sc['events']:
            r = rows[t]
            where = f'<b>{html.escape(tokens[t])}</b> → {html.escape(tokens[t + 1])}'
            answer = (f'switch · {"SML"[key["duration"][t]]} ({key["length"][t]})'
                      if kind != 'false' and key['duration'][t] >= 0
                      else 'switch' if kind != 'false' else 'no switch')
            if kind == 'miss':
                model = f'no switch · P {r["p"]:.2f}'
                result = '<span class="bad">✗ missed</span>'
            else:
                model = f'switch · {"SML"[r["k"]]} · P {r["p"]:.2f}'
                if kind == 'false':
                    result = '<span class="warn">⚠ false alarm</span>'
                else:
                    result = '<span class="ok">✓ caught</span>'
                    if right is not None:
                        result += ('<br>length <span class="ok">✓</span>' if right
                                   else '<br>length <span class="bad">✗</span>')
            lines.append(f'<tr><td class="num">{t + 1}</td><td>{where}</td><td>{answer}</td>'
                         f'<td>{model}</td><td>{result}</td></tr>')
        table = ('<table class="cs-table"><tr><th>Step</th><th>Boundary</th><th>Answer key</th>'
                 f'<th>Model</th><th>Result</th></tr>{"".join(lines)}</table>' if lines
                 else '<div class="cs-empty">No switch in the answer key and no predicted switch.</div>')
        cols.append(f'<div class="cs-col"><div class="cs-name">{html.escape(name)}</div>{table}</div>')
    if not cols:
        return ''
    return ('<div class="cs-res"><div class="cs-h">Answer key — made by us for scoring only, '
            'never given to the models</div><div class="cs-note">Shown after the stream. S / M / L = '
            'length of the new segment (1–2 / 3–6 / 7+ subwords); the number in brackets is the true '
            'length, counted in each model\'s own subwords. P = the model\'s P(switch next).</div>'
            f'<div class="cs-cols">{"".join(cols)}</div></div>')


def idle_view():
    return ('<div class="cs-wrap"><div class="cs-status">Pick an example sentence, then press '
            '<b>Stream</b>. Both models run side by side.</div></div>',
            '<div class="cs-res"><div class="cs-empty">The comparison appears here while the '
            'sentence streams.</div></div>')


def toggle_pause(request: gr.Request):
    sid = request.session_hash
    PAUSED[sid] = not PAUSED.get(sid, False)
    return gr.update(value='Resume' if PAUSED[sid] else 'Pause')


def run_stream(text, pause_ms, request: gr.Request):
    sid = request.session_hash
    PAUSED[sid] = False
    idle = gr.update(value='Pause', interactive=False)
    live = gr.update(value='Pause', interactive=True)
    text = (text or '').strip()
    if not text:
        yield *idle_view(), idle
        return
    state = {}
    for name, m in MODELS.items():
        ids = m['tok'](text, add_special_tokens=False)['input_ids'][:m['max_len'] - 2]
        state[name] = {'ids': ids, 'tokens': m['tok'].convert_ids_to_tokens(ids), 'rows': []}

    # Both models read their next subword at every tick (their subword counts can differ).
    for t in range(max(len(s['ids']) for s in state.values())):
        for name, s in state.items():
            if t >= len(s['ids']):
                continue
            m = MODELS[name]
            prefix = [m['tok'].cls_token_id] + s['ids'][:t + 1]
            # Untimed pass first: during the viewing pause the GPU idles and clocks down, which
            # would add time that is not the model's. Same output; the timed pass below counts.
            step(m['model'], prefix, m['device'])
            if m['device'] == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            p, pd = step(m['model'], prefix, m['device'])
            if m['device'] == 'cuda':
                torch.cuda.synchronize()
            k = max(range(3), key=lambda i: pd[i])
            s['rows'].append({'p': p, 'k': k, 'pdur': pd[k],
                              'ms': 1000 * (time.perf_counter() - t0)})
        yield strips(state), comparison(state, False), live
        time.sleep(max(0, pause_ms) / 1000)
        if PAUSED.get(sid):
            yield strips(state, paused=True), comparison(state, False), gr.update()
            while PAUSED.get(sid):
                time.sleep(0.1)

    for name, s in state.items():
        m, ids = MODELS[name], s['ids']
        # Same sentence in one pass: with the causal mask the outputs must match.
        with torch.no_grad():
            x = torch.tensor([[m['tok'].cls_token_id] + ids + [m['tok'].sep_token_id]],
                             device=m['device'])
            sw, _ = m['model'](x, torch.ones_like(x))
            full = torch.softmax(sw[0, 1:len(ids) + 1], -1)[:, 1].tolist()
        s['diff'] = max(abs(a - r['p']) for a, r in zip(full, s['rows']))
        # Scoring happens only now, after every prediction is made.
        s['key'] = answer_key(m['tok'], text, ids)
        s['score'] = score(s['rows'], s['key'], m['threshold']) if s['key'] else None
    yield strips(state), comparison(state, True) + answer_key_panel(state), idle


def build():
    with gr.Blocks(title='Group 8 - Streaming code-switch prediction', css=CSS,
                   theme=gr.themes.Default(text_size='lg')) as app:
        gr.Markdown('## Group 8 - Streaming code-switch prediction\n'
                    'Both models read the sentence one subword at a time and only see what has '
                    'arrived so far.')
        text = gr.Textbox(label='Sentence (pick an example below)', value=EXAMPLES[0],
                          interactive=False)
        gr.Examples([[e] for e in EXAMPLES], inputs=text, examples_per_page=len(EXAMPLES),
                    label='Example sentences (written for this demo)')
        with gr.Row():
            pause = gr.Slider(0, 1000, value=350, step=50, scale=4,
                              label='Pause between subwords (ms, for viewing only)')
            with gr.Column(scale=1, min_width=160):
                go = gr.Button('Stream', variant='primary')
                hold = gr.Button('Pause', interactive=False)
        first, second = idle_view()
        view = gr.HTML(first)
        res = gr.HTML(second)
        with gr.Accordion('How to read this page', open=False):
            gr.Markdown(HELP)
        go.click(run_stream, [text, pause], [view, res, hold])
        hold.click(toggle_pause, None, hold, queue=False)
    return app


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--mbert-run', default=str(DEFAULT_RUNS['mBERT']))
    p.add_argument('--xlmr-run', default=str(DEFAULT_RUNS['XLM-R']))
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--port', type=int, default=7860)
    p.add_argument('--no-browser', action='store_true')
    a = p.parse_args()
    runs = {k: v for k, v in (('mBERT', a.mbert_run), ('XLM-R', a.xlmr_run))
            if (Path(v) / 'best.pt').exists()}
    if not runs:
        raise SystemExit('no run folder with best.pt found; see --mbert-run / --xlmr-run')
    load_models(runs, a.device)
    build().launch(server_name='127.0.0.1', server_port=a.port, inbrowser=not a.no_browser)


if __name__ == '__main__':
    main()
