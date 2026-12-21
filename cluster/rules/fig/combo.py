"""Do the classical rules add to the attention-output gain start of 0.25? Qwen3 130m baseline, mean over init seeds 1-3 of
(reference minus arm) Dev AgenticBPB (dev_bpb_tool_args), x 0.001; the reference is qwen3_gain's pa1.0 at the same seed.
Per rule: the rule alone, the gain start 0.25 alone (pa0.25, the same three values in both rows), and both together
(orthogonal_pa0.25, xavier_normal_pa0.25). Data: docs/init/qwen3_rules/results/summary.json. Output combo.png / combo.pdf."""
import json
from pathlib import Path
from chart import *
P = json.load(open(Path(__file__).resolve().parent.parent / 'results' / 'summary.json'))['paired']
rules = [('orthogonal', 'Orthogonal'), ('xavier_normal', 'Xavier')]
g = lambda k: P[k]['mean'] * 1000
series = {'Rule alone': [g(k) for k, _ in rules], 'Gain 0.25 alone': [g('pa0.25')] * 2,
          'Both': [g(k + '_pa0.25') for k, _ in rules]}
save(Path(__file__).resolve().parent / 'combo', Bars('Lower Dev AgenticBPB than the reference (x 0.001)', [n for _, n in rules],
     series, range(0, 6), fmt='{:.1f}'.format))
print({k: [round(x, 2) for x in v] for k, v in series.items()})
