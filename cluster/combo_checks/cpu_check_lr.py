"""CPU check of batch B/C arms (12-19). lr arms: the MuonH optimizer's Adam holds the same parameters as the base,
split into two groups; with identical gradients and the step's lr rule (adam_lr x mult), the non-attention-gain
parameters move exactly as in the base, and the first-step move of each attention gain is mult x the base's
(Adam's first step is lr x g/|g|). paprof: init equals pa1.0 except the 6 post_attn_layernorm tensors, layer i at
PROFILE[i]."""
import importlib.util, sys, torch
R = '/scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init/docs/init/qwen3_gain'
sys.path.insert(0, '/scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init')
torch.set_num_threads(2)
def load(arm, tag):
    for k in ('model', 'nanotb_common'): sys.modules.pop(k, None)
    sys.path.insert(0, f'{R}/{arm}')
    s = importlib.util.spec_from_file_location('train_' + tag, f'{R}/{arm}/train.py'); t = importlib.util.module_from_spec(s)
    s.loader.exec_module(t); sys.path.pop(0); return t
def run(arm, tag, mult_expect, seed=1):
    t = load(arm, tag); M = t.M
    m = M.Qwen3(dict(M.CONFIG, seq_len=256)); m.init_weights(seed)
    opt = t.MuonH(m)
    before = [p.detach().clone() for p in opt.adam_params]
    g = torch.Generator().manual_seed(0)
    for p in opt.adam_params: p.grad = torch.randn(p.shape, generator=g)
    for grp in opt.adam.param_groups: grp["lr"] = 1e-3 * grp.get("mult", 1.0)   # the step's lr rule
    opt.adam.step()
    pa = {id(b.post_attn_layernorm) for b in m.layers}
    moves = [(id(p) in pa, (p.detach() - b0)) for p, b0 in zip(opt.adam_params, before)]
    return m, moves, len(opt.adam.param_groups)
_, base, ng0 = run('pa1.0', 'base', 1.0)
for arm, mult in (('pa1.0_lr4', 4.0), ('pa0.25_lr0.25', 0.25)):
    _, mv, ng = run(arm, arm.replace('.', '_'), mult)
    assert ng0 == 1 and ng == 2 and len(mv) == len(base)
    ok_rest = all(torch.allclose(a[1], b[1], rtol=1e-5, atol=1e-9) for a, b in zip(mv, base) if not a[0])
    r = [float((a[1].abs().mean() / b[1].abs().mean())) for a, b in zip(mv, base) if a[0]]
    ok = ok_rest and len(r) == 6 and all(abs(x - mult) < 1e-3 * mult for x in r)
    print(arm, 'rest equal', ok_rest, 'gain move ratio', [round(x, 4) for x in r], 'OK' if ok else 'FAIL'); assert ok
P = (0.60, 0.62, 0.75, 0.94, 1.53, 2.13)
for seed in (1, 2, 3):
    def sd(arm, n):
        s = importlib.util.spec_from_file_location(n, f'{R}/{arm}/model.py'); mm = importlib.util.module_from_spec(s); s.loader.exec_module(mm)
        x = mm.Qwen3(dict(mm.CONFIG, seq_len=2048)); x.init_weights(seed); return x.state_dict()
    b, x = sd('pa1.0', f'b{seed}'), sd('paprof', f'p{seed}')
    pa = [k for k in x if k.endswith('post_attn_layernorm')]
    diff = {k for k in x if not torch.equal(x[k], b[k])}
    ok = diff == set(pa) and all(torch.allclose(x[k], torch.full_like(x[k], v)) for k, v in zip(pa, P))
    print(seed, 'paprof changed', len(diff), [round(float(x[k][0]), 2) for k in pa], 'OK' if ok else 'FAIL'); assert ok
print('ALL OK')
