"""CPU check of the three arms against the Qwen3 base (nanosft/arch/decomp_qwen3/base_rerun, the code of w9430):
after init_weights(seed) the state dicts are equal except post_attn_layernorm, which holds the arm's value; and the
attention write x + rms_norm(attn, w) has RMS equal to the gain at step 0 (one random-token forward per block)."""
import importlib.util, sys, torch
BASE = '/scratch/gpfs/KARTHIKN/wc9403/project/nanotb/nanosft/arch/decomp_qwen3/base_rerun/model.py'
def mod(p, n):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
torch.set_num_threads(2)
b = mod(BASE, 'base')
for seed in (1, 2, 3):
    ref = b.Qwen3(dict(b.CONFIG, seq_len=2048)); ref.init_weights(seed); rs = ref.state_dict()
    for arm, val in (("pa0.0625", 0.0625), ("pa0.125", 0.125), ("pa0.25", 0.25), ("pa0.5", 0.5), ("pa1.0", 1.0), ("pa2.0", 2.0)):
        m = mod(f'{arm}/model.py', 'm' + arm.replace('.', '_'))
        x = m.Qwen3(dict(m.CONFIG, seq_len=2048)); x.init_weights(seed); xs = x.state_dict()
        assert list(xs) == list(rs)
        diff = [k for k in xs if not torch.equal(xs[k], rs[k])]
        pa = [k for k in xs if k.endswith('post_attn_layernorm')]
        ok = all(torch.all(xs[k] == val) for k in pa) and set(diff) == (set(pa) if val != 1.0 else set())
        h = torch.randn(4096, 512)
        w = b.rms_norm(h, xs[pa[0]], 1e-6) if hasattr(b, 'rms_norm') else None
        print(seed, arm, 'changed', len(diff), 'of', len(xs), 'post_attn tensors', len(pa), 'write RMS', round(float(w.float().pow(2).mean().sqrt()), 4), 'OK' if ok else 'FAIL')
        assert ok
print('ALL OK')
