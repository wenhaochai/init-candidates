"""Equivalent compute of the attention-gain start 0.25, read off a size ladder of the start-1.0 baseline, with the scaling
law BPB = E + A C^-alpha. Dev AgenticBPB (bpb_tool_args) against training compute C = 6 N D, N = non-embedding parameters
(both embedding tables left out, as in Kaplan et al. 2020), D = training tokens. Both axes are log, the BPB axis as
log(BPB - E), so the law is a straight line; the tick labels are raw BPB.

long: one epoch (64.65B tokens). Ladder: the published baseline at 130m, 300m, 520m, 1.2B (N = 22.8M, 102.7M, 339.8M,
  906.1M; project/nanotb/nanosft/overtrain/<size>/curve.jsonl, last point). E, A, alpha fitted by least squares on BPB
  (E free in [0, min BPB), several starts). Start 0.25 at 130m: mean of the two one-epoch seeds
  (marin_store_big/init_qwen3_ladder/130m_g0.25 and 130m_g0.25_s1).
short: 4,959 steps (2.60B tokens). Ladder: the width-512 depth ladder at start 1.0, 6 layers (N = 22.8M, mean of seeds 1-6,
  marin_store_big/init_qwen3_gain/pa1.0_s*) and 24 layers (N = 91.2M, seeds 1-2, sd24_pa1.0_s*). Two points cannot fix E, so
  the short line takes E from the long fit (the floor of the same data and metric) and runs through both points; past 24
  layers it is extended dashed. Start 0.25: 6 layers (pa0.25_s1..6) and 24 layers (sd24_pa0.25_s1..2).
Each arrow runs from a 0.25 point to the compute where the start-1.0 line reaches the same BPB; its label is that multiple.
Output ladder_eq_long.png/pdf and ladder_eq_short.png/pdf."""
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from chart import *

HERE = Path(__file__).resolve().parent
G = '/scratch/gpfs/KARTHIKN/wc9403/marin_store_big/'
OT = '/scratch/gpfs/KARTHIKN/wc9403/project/nanotb/nanosft/overtrain/'
res = lambda a, n: sum(json.load(open(f'{G}init_qwen3_gain/{a}_s{s}/result.json'))['dev_bpb_tool_args'] for s in range(1, n + 1)) / n
sd = lambda a: sum(json.load(open(f'{G}init_qwen3_gain/sd24_{a}_s{s}/result.json'))['dev_bpb_tool_args'] for s in (1, 2)) / 2
end = lambda p: [json.loads(l) for l in open(p)][-1]['bpb_tool_args']


def chart(stem, E, C, L, names, line, last, ours, xr, yr, xt, yt, offs, dash_to):
    """line(c): start-1.0 BPB at compute c, solid up to compute `last`, dashed to `dash_to`. ours: [(C, BPB)] of start 0.25.
    offs: (dx, dy, anchor) of each ladder name. The y axis is log(BPB - E); ticks yt are raw BPB."""
    a = Axes('Training compute (FLOPs)', 'Dev AgenticBPB', xr, (yr[0] - E, yr[1] - E), xt, [v - E for v in yt],
             xlog=True, ylog=True, yfmt=lambda v: f'{v + E:.2f}')
    r = lambda l: l - E
    seg = lambda c0, c1: [math.exp(math.log(c0) + (math.log(c1) - math.log(c0)) * i / 60) for i in range(61)]
    xd = seg(C[0], last)
    a.body += stroke('M' + a.path(seg(last, dash_to), [r(line(c)) for c in seg(last, dash_to)]), '#A8A8A8', 3)\
        .replace('/>', ' stroke-dasharray="14 12"/>')
    a.line(C, [r(l) for l in L], '', REF, start=None, fit=(xd, [r(line(c)) for c in xd]))
    for c, l, n, d in zip(C, L, names, offs):
        a.over += text(a.X(c) + d[0], a.Y(r(l)) + d[1], n, NAME, d[2])
    out = []
    for i, (c0, o) in enumerate(ours):
        a.line([c0], [r(o)], '', OURS, start=None)
        grid = [c0 * math.exp(k / 20000) for k in range(1, 20000)]
        ce = next(c for c in grid if line(c) <= o)
        x0, x1, y = a.X(c0) + 24, a.X(ce), a.Y(r(o))
        if x1 - x0 > 30:
            a.over += stroke(f'M{x0:.1f} {y:.1f}H{x1 - 16:.1f}', INK, 4)
            a.over += f'<polygon points="{x1:.1f},{y:.1f} {x1 - 20:.1f},{y - 10:.1f} {x1 - 20:.1f},{y + 10:.1f}" fill="{INK}"/>'
            a.over += text((x0 + x1) / 2, y + 62, f'×{ce / c0:.2f}', END, 'middle', ORANGE)
        else:                                        # too close to draw an arrow: the multiple sits right of the dot
            a.over += text(x0 + 40, y + 52, f'×{ce / c0:.2f}', END, 'start', ORANGE)
        out.append(round(ce / c0, 3))
    save(HERE / stem, a)
    return out


# long: the published baseline ladder at 64.65B tokens
D = 64.65e9
Cl = np.array([6 * n * 1e6 * D for n in (22.8, 102.7, 339.8, 906.1)])
Ll = np.array([end(OT + s + '/curve.jsonl') for s in ('130m', '300m', '520m', '1_2b')])
x = np.log(Cl / Cl[0])
fits = [least_squares(lambda p: p[0] + p[1] * np.exp(-p[2] * x) - Ll, [e0, Ll[0] - e0, a0], bounds=([0, 0, 0.01], [Ll.min() - 1e-4, 1, 5]))
        for e0 in np.linspace(0, 0.09, 10) for a0 in (0.2, 0.5, 1, 2)]
E, A, al = min(fits, key=lambda q: q.cost).x
print('long fit E', round(E, 4), 'A', round(A, 4), 'alpha', round(al, 3), 'residuals x1e-3', np.round((E + A * np.exp(-al * x) - Ll) * 1000, 2))
lline = lambda c: E + A * (c / Cl[0]) ** -al
ours_l = (end(G + 'init_qwen3_ladder/130m_g0.25/curve.jsonl') + end(G + 'init_qwen3_ladder/130m_g0.25_s1/curve.jsonl')) / 2
print('long', chart('ladder_eq_long', E, list(Cl), list(Ll), ['130m', '300m', '520m', '1.2B'], lline, Cl[-1], [(Cl[0], ours_l)],
                    (3e18, 6e20), (0.089, 0.2), [1e19, 3e19, 1e20, 3e20], [0.09, 0.1, 0.12, 0.15, 0.2],
                    [(0, -42, 'middle'), (34, -24, 'start'), (34, -24, 'start'), (0, -42, 'middle')], Cl[-1]))

# short: depth ladder at 2.60B tokens, E shared with the long fit
D = 2.6e9
Cs = [6 * n * 1e6 * D for n in (22.8, 91.2)]
Ls = [res('pa1.0', 6), sd('pa1.0')]
b = math.log((Ls[1] - E) / (Ls[0] - E)) / math.log(Cs[1] / Cs[0])
sline = lambda c: E + (Ls[0] - E) * (c / Cs[0]) ** b
print('short exponent', round(-b, 3), chart('ladder_eq_short', E, Cs, Ls, ['6 layers', '24 layers'], sline, Cs[1],
                                            [(Cs[0], res('pa0.25', 6)), (Cs[1], sd('pa0.25'))], (1.6e17, 2.6e18), (0.16, 0.21),
                                            [2e17, 5e17, 1e18, 2e18], [0.16, 0.17, 0.18, 0.19, 0.2, 0.21],
                                            [(0, -42, 'middle'), (34, -24, 'start')], 2.3e18))
