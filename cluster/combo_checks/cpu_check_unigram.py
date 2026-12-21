"""CPU check of the unigram arm (12-19): at seeds 1-3 the arm's init equals the base draw except embed.weight and
lm_head.weight; embed rows all moved by the same vector (per-element RMS C); lm_head row v moved by a_v * u with a
matching the centred unigram log-probabilities over K."""
import importlib.util, math, numpy as np, torch
H = '/scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init/docs/init/qwen3_rules'
def mod(p, n):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
torch.set_num_threads(2)
B, U = mod(f'{H}/src/model.py', 'b'), mod(f'{H}/unigram/model.py', 'u'); R = mod(f'{H}/unigram/init_rule.py', 'r')
cnt = np.load(f'{H}/unigram/counts_train.npy').astype(np.float64); lp = np.log((cnt + .5) / (cnt + .5).sum())
for seed in (1, 2, 3):
    b = B.Qwen3(dict(B.CONFIG, seq_len=2048)); b.init_weights(seed); bs = b.state_dict()
    x = U.Qwen3(dict(U.CONFIG, seq_len=2048)); x.init_weights(seed); xs = x.state_dict()
    diff = {k for k in xs if not torch.equal(xs[k], bs[k])}
    de = (xs['embed.weight'] - bs['embed.weight']).double(); dh = (xs['lm_head.weight'] - bs['lm_head.weight']).double()
    u = R.direction(512, seed, 'cpu')
    same_row = float((de - de[0]).abs().max()); rms = float(de[0].pow(2).mean().sqrt())
    a = dh @ u; resid = float((dh - a[:, None] * u[None, :]).abs().max())
    corr = float(np.corrcoef(a.numpy(), lp)[0, 1]); scale = float(a.std() / (lp.std() / R.K[seed]))
    ok = diff == {'embed.weight', 'lm_head.weight'} and same_row < 1e-6 and abs(rms - R.C) < 1e-3 and resid < 1e-5 and corr > 0.99999 and abs(scale - 1) < 1e-4
    print(seed, 'changed', sorted(diff), 'embed shift same in every row', same_row, 'RMS', round(rms, 4), 'head tilt corr', round(corr, 6), 'OK' if ok else 'FAIL'); assert ok
print('ALL OK')
