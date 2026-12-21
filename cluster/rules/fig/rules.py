"""Gain of each init change on the Qwen3 130m baseline: mean over init seeds 1-3 of (reference minus arm) Dev AgenticBPB
(dev_bpb_tool_args), in units of 0.001; the reference is qwen3_gain's pa1.0 at the same seed. Data:
docs/init/qwen3_rules/results/summary.json. Output rules.png / rules.pdf."""
import json
from pathlib import Path
from chart import *
P = json.load(open(Path(__file__).resolve().parent.parent / 'results' / 'summary.json'))['paired']
order = [('pa0.25', 'Attention gain starts at 0.25'), ('orthogonal', 'Orthogonal'), ('mimetic', 'Mimetic'),
         ('xavier_normal', 'Xavier'), ('pytorch_default', 'PyTorch default'), ('kaiming_normal', 'Kaiming')]
cats = [n for _, n in order]
vals = [P[k]['mean'] * 1000 for k, _ in order]
save(Path(__file__).resolve().parent / 'rules', Bars('Lower Dev AgenticBPB than the reference (x 0.001)', cats, {'gain': vals},
     range(0, 6), ours=(cats[0],), fmt='{:.1f}'.format))
print([round(v, 2) for v in vals])
