"""Gain of the attention-gain start 0.25 over the 130m long runs: (G=1.0 minus G=0.25) Dev AgenticBPB (bpb_tool_args) at
each eval point, x 0.001, against the fraction of the one-epoch run. Seed 1: both runs new (130m_g1.0_s1, 130m_g0.25_s1).
Seed 0: the published run (project/nanotb/nanosft/overtrain/130m/curve.jsonl) against 130m_g0.25. Data:
marin_store_big/init_qwen3_ladder/<run>/curve.jsonl. Output gap.png / gap.pdf."""
import json
from pathlib import Path
from chart import *
D = '/scratch/gpfs/KARTHIKN/wc9403/marin_store_big/init_qwen3_ladder/'
f = lambda p: {round(r['frac'], 2): r['bpb_tool_args'] for r in map(json.loads, open(p))}
P = f('/scratch/gpfs/KARTHIKN/wc9403/project/nanotb/nanosft/overtrain/130m/curve.jsonl')
s0, b1, s1 = f(D + '130m_g0.25/curve.jsonl'), f(D + '130m_g1.0_s1/curve.jsonl'), f(D + '130m_g0.25_s1/curve.jsonl')
x0 = sorted(s0); y0 = [(P[k] - s0[k]) * 1000 for k in x0]
x1 = sorted(k for k in s1 if k in b1); y1 = [(b1[k] - s1[k]) * 1000 for k in x1]
X = sorted(set(x0) | set(x1))
a = Axes('Fraction of training', 'Improvement in Dev AgenticBPB (x 0.001)', (0.05, max(X) + 0.08), (-6, 4),
         X, [-6, -4, -2, 0, 2, 4], xfmt='{:.0%}'.format, yfmt='{:g}'.format)
a.line(x0, y0, '', REF, fmt='{:.1f}'.format, start=None)
if x0[-1] < x1[-1]:   # seed 0 still running: its value and name go under its last point, clear of the seed-1 line
    px, py = a.X(x0[-1]), a.Y(y0[-1])
    a.over += text(px, py + 76, '{:.1f}'.format(y0[-1]), END, 'middle') + text(px, py + 116, 'Published reference', '500 34px IS', 'middle')
else:
    a.ends.append([a.Y(y0[-1]) + 4, a.X(x0[-1]) + 42, '{:.1f}'.format(y0[-1]), 'Published reference'])
a.line(x1, y1, 'New reference', OURS, fmt='{:.1f}'.format, start='above')
save(Path(__file__).resolve().parent / 'gap', a)
print(list(zip(x0, [round(v, 2) for v in y0])), list(zip(x1, [round(v, 2) for v in y1])))
