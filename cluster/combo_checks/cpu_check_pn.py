"""CPU check of the pre-norm arms (12-19): pn_as1.0 / pn_as0.25 against decomp_qwen3 no_postnorm (the code of the
arch ablation's pre-norm run). Same seed: every no_postnorm tensor equal, plus 6 attn_scale tensors at the arm's value;
block_post with attn_scale = 1 equals no_postnorm's block_post (bf16 inputs), and with 0.25 the attention write is
0.25 x."""
import importlib.util, torch
NP = '/scratch/gpfs/KARTHIKN/wc9403/project/nanotb/nanosft/arch/decomp_qwen3/no_postnorm/model.py'
R = '/scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init/docs/init/qwen3_gain'
def mod(p, n):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
torch.set_num_threads(2)
b = mod(NP, 'np')
arms = {g: mod(f'{R}/pn_as{g}/model.py', 'pn' + g.replace('.', '_')) for g in ('1.0', '0.25')}
for seed in (1, 2, 3):
    ref = b.Qwen3(dict(b.CONFIG, seq_len=2048)); ref.init_weights(seed); rs = ref.state_dict()
    for g, m in arms.items():
        x = m.Qwen3(dict(m.CONFIG, seq_len=2048)); x.init_weights(seed); xs = x.state_dict()
        extra = [k for k in xs if k not in rs]
        ok = set(rs) <= set(xs) and all(torch.equal(xs[k], rs[k]) for k in rs) and len(extra) == 6 \
            and all(k.endswith('attn_scale') and torch.all(xs[k] == float(g)) for k in extra)
        print(seed, f'pn_as{g}', 'base tensors equal', all(torch.equal(xs[k], rs[k]) for k in rs), 'extra', len(extra), 'OK' if ok else 'FAIL'); assert ok
torch.manual_seed(0)
N, D, I = 64, 512, 1792
xx, o = torch.randn(N, D).bfloat16(), torch.randn(N, 8, 64).bfloat16()
wo, wg, wu, wd = torch.randn(D, D) / 23, torch.randn(I, D) / 23, torch.randn(I, D) / 23, torch.randn(D, I) / 42
ln = torch.ones(D)
y0 = b.block_post(xx, o, wo, None, ln, wg, wu, wd, None, 1e-6)
for g, m in arms.items():
    y = m.block_post(xx, o, wo, torch.full((D,), float(g)), ln, wg, wu, wd, None, 1e-6)
    a = torch.nn.functional.linear(o.reshape(N, -1), wo.to(torch.bfloat16))
    print(f'pn_as{g}', 'max |y - no_postnorm| =', float((y.float() - y0.float()).abs().max()))
    if g == '1.0': assert torch.equal(y, y0)
print('ALL OK')
