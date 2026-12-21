"""CPU check of the six Qwen3 rule arms against the Qwen3 base (decomp_qwen3/base_rerun, the code of w9430), seeds 1-3:
which tensors change, by what factor or structure, and that the structure rules keep each matrix's Frobenius norm."""
import importlib.util, math, sys, torch
BASE = '/scratch/gpfs/KARTHIKN/wc9403/project/nanotb/nanosft/arch/decomp_qwen3/base_rerun/model.py'
def mod(p, n):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
torch.set_num_threads(2)
b = mod(BASE, 'base')
MATS = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')
def kind(k): return next((n for n in MATS if f'.{n}.' in k), None)
ok_all = True
for seed in (1, 2, 3):
    ref = b.Qwen3(dict(b.CONFIG, seq_len=2048)); ref.init_weights(seed); rs = ref.state_dict()
    for arm in ('kaiming_normal', 'xavier_normal', 'pytorch_default', 'kaiming_postact', 'mimetic', 'orthogonal'):
        m = mod(f'{arm}/model.py', 'm' + arm)
        x = m.Qwen3(dict(m.CONFIG, seq_len=2048)); x.init_weights(seed); xs = x.state_dict()
        assert list(xs) == list(rs)
        diff = [k for k in xs if not torch.equal(xs[k], rs[k])]
        kinds = sorted({kind(k) for k in diff})
        msg, ok = '', True
        if arm in ('kaiming_normal', 'xavier_normal', 'pytorch_default', 'kaiming_postact'):
            fac = {}
            for k in diff:
                r = float((xs[k].double().norm() / rs[k].double().norm())); fac.setdefault(kind(k), set()).add(round(r, 4))
                o, i = rs[k].shape
                want = {'kaiming_normal': math.sqrt(2), 'pytorch_default': 1 / math.sqrt(3), 'kaiming_postact': math.sqrt(2),
                        'xavier_normal': math.sqrt(2 * i / (i + o))}[arm]
                cos = float(torch.nn.functional.cosine_similarity(xs[k].double().flatten(), rs[k].double().flatten(), 0))
                ok &= abs(r - want) < 1e-5 and cos > 1 - 1e-9
            expect = {'kaiming_normal': set(MATS), 'pytorch_default': set(MATS), 'kaiming_postact': {'down_proj'},
                      'xavier_normal': {'gate_proj', 'up_proj', 'down_proj'}}[arm]
            ok &= set(kinds) == expect
            msg = ' '.join(f'{n}x{sorted(v)}' for n, v in sorted(fac.items()))
        else:
            nr = max(abs(float(xs[k].double().norm() / rs[k].double().norm()) - 1) for k in diff)
            ok &= nr < 1e-5
            if arm == 'mimetic':
                ok &= set(kinds) == {'q_proj', 'o_proj'}
                hd = m.CONFIG['head_dim']; q = xs['layers.0.q_proj.weight'].double(); kk = xs['layers.0.k_proj.weight'].double()
                c = float(torch.nn.functional.cosine_similarity(q[:hd].flatten(), kk[:hd].flatten(), 0)); ok &= c > 0.999999
                msg = f'cos(q0,k0)={c:.6f}'
            else:
                ok &= set(kinds) == set(MATS)
                sv = torch.linalg.svdvals(xs['layers.0.gate_proj.weight'].double()); msg = f'gate sv max/min={float(sv.max()/sv.min()):.6f}'
                ok &= float(sv.max() / sv.min()) < 1 + 1e-6
            msg += f' norm err {nr:.1e}'
        ok_all &= ok
        print(seed, arm, 'changed', len(diff), 'of', len(xs), kinds, msg, 'OK' if ok else 'FAIL', flush=True)
print('ALL OK' if ok_all else 'FAIL')
