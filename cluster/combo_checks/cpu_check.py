"""CPU check of the 12-19 arms against the Qwen3 base draw (same seed): pm0.25 / pm2.0 change only the 6 post_mlp_layernorm
tensors (to the arm's value); orthogonal_pa0.25 / xavier_normal_pa0.25 equal their rule arm except the 6 post_attn_layernorm
tensors, which hold 0.25."""
import importlib.util, os, sys, torch
R = '/scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init/docs/init'
def mod(p, n):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
torch.set_num_threads(2)
def sd(path, n, seed):
    m = mod(path, n); x = m.Qwen3(dict(m.CONFIG, seq_len=2048)); x.init_weights(seed); return x.state_dict()
for seed in (1, 2, 3):
    base = sd(f'{R}/qwen3_gain/pa1.0/model.py', f'b{seed}', seed)
    for arm, val in (('pm0.25', 0.25), ('pm2.0', 2.0)):
        xs = sd(f'{R}/qwen3_gain/{arm}/model.py', f'{arm.replace(".", "_")}{seed}', seed)
        diff = {k for k in xs if not torch.equal(xs[k], base[k])}; pm = {k for k in xs if k.endswith('post_mlp_layernorm')}
        ok = diff == pm and len(pm) == 6 and all(torch.all(xs[k] == val) for k in pm)
        print(seed, arm, 'changed', len(diff), 'OK' if ok else 'FAIL'); assert ok
    for r in ('orthogonal', 'xavier_normal'):
        ref = sd(f'{R}/qwen3_rules/{r}/model.py', f'{r}{seed}', seed)
        xs = sd(f'{R}/qwen3_rules/{r}_pa0.25/model.py', f'{r}c{seed}', seed)
        diff = {k for k in xs if not torch.equal(xs[k], ref[k])}; pa = {k for k in xs if k.endswith('post_attn_layernorm')}
        nb = sum(not torch.equal(ref[k], base[k]) for k in ref)
        ok = diff == pa and len(pa) == 6 and all(torch.all(xs[k] == 0.25) for k in pa) and nb > 0
        print(seed, r + '_pa0.25', 'vs rule changed', len(diff), 'rule vs base changed', nb, 'OK' if ok else 'FAIL'); assert ok
print('ALL OK')
