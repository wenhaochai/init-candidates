"""Measure K = mean over tokens of (final hidden . u) at init for init_rule.C, seeds 1-3, on train-split windows (CPU),
then the start loss of: the base, the shift only, and shift + tilt. Prints a K dict to paste into init_rule.py."""
import importlib.util, json, math, sys
import numpy as np, torch
H = '/scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init/docs/init/qwen3_rules'
def mod(p, n):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
M = mod(f'{H}/src/model.py', 'm'); R = mod(f'{H}/unigram/init_rule.py', 'r')
tok = np.memmap('/scratch/gpfs/KARTHIKN/wc9403/marin_store_big/nanotb_public/dev/train/tokens.bin', dtype=np.uint32, mode='r')
B, T = 4, 512
rng = np.random.default_rng(7); st = rng.integers(0, len(tok) - T - 1, B)
win = torch.from_numpy(np.stack([np.asarray(tok[s:s + T + 1]).astype(np.int64) for s in st]))
ids, tgt = win[:, :-1], win[:, 1:]
cu, ml = M.doc_boundaries(ids)
cfg = dict(M.CONFIG, seq_len=T)
def loss(m):
    rope = M.rope_tables(T, cfg['head_dim'], cfg['rope_theta'], 'cpu')
    cos, sin = rope[0][:T].repeat(B, 1), rope[1][:T].repeat(B, 1)
    h = m.hidden(ids.flatten(), cos, sin, cu, ml).float()
    tot = 0.0
    for i in range(0, h.shape[0], 256):
        lg = h[i:i + 256] @ m.lm_head.weight.float().T
        tot += float(torch.nn.functional.cross_entropy(lg, tgt.flatten()[i:i + 256], reduction='sum'))
    return h, tot / h.shape[0]
out = {}
for seed in (1, 2, 3):
    m = M.Qwen3(cfg); m.init_weights(seed); _, l0 = loss(m)
    u = R.shift(m, seed); h, l1 = loss(m)
    p = (h.double() @ u.double()); k = float(p.mean())
    R.tilt(m, u, k); _, l2 = loss(m)
    out[seed] = k
    print(json.dumps({'seed': seed, 'C': R.C, 'K': k, 'proj_sd_over_mean': float(p.std() / p.mean()),
                      'loss_base': l0, 'loss_shift': l1, 'loss_shift_tilt': l2}), flush=True)
print('K =', {s: round(k, 4) for s, k in out.items()})
