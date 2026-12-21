"""CPU check of the 12-19 thesis arms. E2 (iso-ratio): init equals pa1.0 at the same seed except the 12 output gains,
which hold (pa, pm). E3 (frozen): the Adam step moves every parameter as pa1.0's step does, except the 6 attention
gains, which do not move (lr x 0). E5 (depth): 12 and 24 layers, the attention gains hold the start, MLP gains 1."""
import importlib.util, sys, torch
R = '/scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init/docs/init/qwen3_gain'
sys.path.insert(0, '/scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init')
torch.set_num_threads(2)
def mod(p, n):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
def sd(arm, seed):
    m = mod(f'{R}/{arm}/model.py', arm.replace('.', '_') + str(seed)); x = m.Qwen3(dict(m.CONFIG, seq_len=2048)); x.init_weights(seed); return x
for seed in (1, 2, 3):
    b = sd('pa1.0', seed).state_dict()
    for arm, pa, pm in (('pa0.5_pm2.0', .5, 2.), ('pa1.0_pm4.0', 1., 4.), ('pa0.125_pm0.5', .125, .5), ('pa2.0_pm2.0', 2., 2.)):
        x = sd(arm, seed).state_dict()
        diff = {k for k in x if not torch.equal(x[k], b[k])}
        want = {k for k in x if (k.endswith('post_attn_layernorm') and pa != 1) or (k.endswith('post_mlp_layernorm') and pm != 1)}
        ok = diff == want and all(torch.all(x[k] == (pa if k.endswith('post_attn_layernorm') else pm)) for k in want)
        print(seed, arm, 'changed', len(diff), 'OK' if ok else 'FAIL'); assert ok
def load(arm, tag):
    for k in ('model', 'nanotb_common'): sys.modules.pop(k, None)
    sys.path.insert(0, f'{R}/{arm}')
    t = mod(f'{R}/{arm}/train.py', 'train_' + tag); sys.path.pop(0); return t
def step(arm):
    t = load(arm, arm.replace('.', '_')); M = t.M
    m = M.Qwen3(dict(M.CONFIG, seq_len=256)); m.init_weights(1); opt = t.MuonH(m)
    before = [p.detach().clone() for p in opt.adam_params]; g = torch.Generator().manual_seed(0)
    for p in opt.adam_params: p.grad = torch.randn(p.shape, generator=g)
    for grp in opt.adam.param_groups: grp["lr"] = 1e-3 * grp.get("mult", 1.0)
    opt.adam.step(); pa = {id(b_.post_attn_layernorm) for b_ in m.layers}
    return [(id(p) in pa, p.detach() - b0) for p, b0 in zip(opt.adam_params, before)]
base = step('pa1.0')
for arm in ('pa1.0_frozen', 'pa0.25_frozen'):
    mv = step(arm)
    ok_rest = all(torch.allclose(a[1], b_[1], rtol=1e-5, atol=1e-9) for a, b_ in zip(mv, base) if not a[0])
    frozen = [float(a[1].abs().max()) for a in mv if a[0]]
    ok = ok_rest and len(frozen) == 6 and max(frozen) == 0
    print(arm, 'rest equal', ok_rest, 'attention gain max move', max(frozen), 'OK' if ok else 'FAIL'); assert ok
for L in (12, 24):
    for g in (1.0, 0.5, 0.25, 0.125):
        x = sd(f'sd{L}_pa{g}', 1)
        pas = [blk.post_attn_layernorm for blk in x.layers]; pms = [blk.post_mlp_layernorm for blk in x.layers]
        ok = len(x.layers) == L and all(torch.all(p == g) for p in pas) and all(torch.all(p == 1) for p in pms)
        print(f'sd{L}_pa{g}', 'layers', len(x.layers), 'params', sum(p.numel() for p in x.parameters()), 'OK' if ok else 'FAIL'); assert ok
print('ALL OK')
