"""CPU check of pa0.25_pm0.25 (12-19): against pa0.25 at the same seed, only the 6 post_mlp_layernorm tensors differ and
hold 0.25; against pa1.0 the 12 output gains differ (all 0.25).."""
import importlib.util, torch
R = '/scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init/docs/init/qwen3_gain'
def mod(p, n):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
torch.set_num_threads(2)
def build(arm, seed):
    m = mod(f'{R}/{arm}/model.py', arm.replace('.', '_') + str(seed)); x = m.Qwen3(dict(m.CONFIG, seq_len=2048)); x.init_weights(seed); return x
for seed in (1, 2, 3):
    a, b, c = (build(n, seed).state_dict() for n in ('pa0.25_pm0.25', 'pa0.25', 'pa1.0'))
    d1 = {k for k in a if not torch.equal(a[k], b[k])}; pm = {k for k in a if k.endswith('post_mlp_layernorm')}
    d2 = {k for k in a if not torch.equal(a[k], c[k])}
    pa = {k for k in a if k.endswith('post_attn_layernorm')}
    ok = d1 == pm and len(pm) == 6 and d2 == pm | pa and all(torch.all(a[k] == 0.25) for k in pm | pa)
    print(seed, 'vs pa0.25 changed', len(d1), 'vs pa1.0 changed', len(d2), 'OK' if ok else 'FAIL'); assert ok
print('ALL OK')
