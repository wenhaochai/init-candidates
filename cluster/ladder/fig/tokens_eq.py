"""Equivalent training tokens of the attention-gain start 0.25 at 130m. Dev AgenticBPB (bpb_tool_args) against training
tokens (log), for the default start 1.0 and for 0.25, at the two full runs of the same recipe (linear schedule, constant for
the first 20% of the steps, 524,288 tokens per step): short = 4,959 steps (2.60B tokens), mean of seeds 1-6
(marin_store_big/init_qwen3_gain/pa{1.0,0.25}_s*/result.json); long = 123,311 steps (64.65B tokens), mean of seeds 0 and 1
(seed 0 of 1.0: project/nanotb/nanosft/overtrain/130m/curve.jsonl; the rest: marin_store_big/init_qwen3_ladder/130m_g*/curve.jsonl).
The start-1.0 line joins its two points, BPB linear in log tokens; past the long run it is extended (dashed). The 0.25 points are dots only. The arrow
from each 0.25 point runs to where the start-1.0 line reaches the same BPB, and its label is that token multiple.
Output tokens_eq.png / tokens_eq.pdf."""
import json
import math
from pathlib import Path
from chart import *

G = '/scratch/gpfs/KARTHIKN/wc9403/marin_store_big/'
res = lambda a: sum(json.load(open(f'{G}init_qwen3_gain/{a}_s{s}/result.json'))['dev_bpb_tool_args'] for s in range(1, 7)) / 6
end = lambda p: [json.loads(l) for l in open(p)][-1]['bpb_tool_args']
T = [2.6, 64.65]                                   # billions of tokens: 4,959 and 123,311 steps of 524,288
base = [res('pa1.0'), (end('/scratch/gpfs/KARTHIKN/wc9403/project/nanotb/nanosft/overtrain/130m/curve.jsonl')
                       + end(G + 'init_qwen3_ladder/130m_g1.0_s1/curve.jsonl')) / 2]
ours = [res('pa0.25'), (end(G + 'init_qwen3_ladder/130m_g0.25/curve.jsonl') + end(G + 'init_qwen3_ladder/130m_g0.25_s1/curve.jsonl')) / 2]
k = (base[1] - base[0]) / math.log(T[1] / T[0])   # BPB per e-fold of tokens on the start-1.0 line
eq = [t * math.exp((o - b) / k) for t, b, o in zip(T, base, ours)]
print('start 1.0', [round(v, 5) for v in base], 'start 0.25', [round(v, 5) for v in ours],
      'multiples', [round(e / t, 3) for e, t in zip(eq, T)])

a = Axes('Training tokens', 'Dev AgenticBPB', (1, 160), (0.165, 0.21), [1, 2, 5, 10, 20, 50, 100],
         [0.17, 0.18, 0.19, 0.20, 0.21], xlog=True, xfmt=lambda v: f'{v:g}B', yfmt='{:.2f}'.format)
a.line(T, base, '', REF, start=None)
for t, o in zip(T, ours):                          # two separate runs: dots, no line between them
    a.line([t], [o], '', OURS, start=None)
x2 = 110
a.body = stroke(f'M{a.X(T[1]):.1f} {a.Y(base[1]):.1f}L{a.X(x2):.1f} {a.Y(base[1] + k * math.log(x2 / T[1])):.1f}', GREY, 8)\
    .replace('/>', ' stroke-dasharray="18 14"/>') + a.body
for t, o, e in zip(T, ours, eq):
    x0, x1, y = a.X(t) + 24, a.X(e), a.Y(o)
    a.over += stroke(f'M{x0:.1f} {y:.1f}H{x1 - 16:.1f}', INK, 4)
    a.over += f'<polygon points="{x1:.1f},{y:.1f} {x1 - 20:.1f},{y - 10:.1f} {x1 - 20:.1f},{y + 10:.1f}" fill="{INK}"/>'
    a.over += text((x0 + x1) / 2, y + 62, f'×{e / t:.2f}', END, 'middle', ORANGE)
a.over += text(a.X(T[0]) - 30, a.Y(base[0]) - 8, 'Start 1.0', NAME, 'end')
a.over += text(a.X(T[0]) - 30, a.Y(ours[0]) + 30, 'Start 0.25', NAME, 'end', ORANGE)
save(Path(__file__).resolve().parent / 'tokens_eq', a)
