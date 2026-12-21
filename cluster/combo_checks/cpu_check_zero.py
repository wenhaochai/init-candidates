"""CPU check of the zero-start arms (12-19): pa0.0 (attention-output gain 0), pm0.0 (MLP-output gain 0), pa0.0_pm0.0
(both 0). 1. Init equals pa1.0 at the same seed except the named gains, which hold 0. 2. One forward/backward on CPU
(seq 128): loss finite; with a zero gain, its branch's matrices get exactly zero gradient and the gain itself a nonzero
one; with both zero the hidden state is the embedding alone. 3. The trainer's MuonH pieces on a zero gradient (clip_,
newton_schulz, norm_preserving) leave the matrix unchanged and finite: no NaN from the first step."""
import importlib.util, sys, torch
R = '/scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init/docs/init/qwen3_gain'
torch.set_num_threads(2)
def mod(p, n):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
def build(arm, seed, T=2048):
    m = mod(f'{R}/{arm}/model.py', arm.replace('.', '_') + str(seed) + str(T)); x = m.Qwen3(dict(m.CONFIG, seq_len=T)); x.init_weights(seed); return m, x
WANT = {'pa0.0': ('post_attn_layernorm',), 'pm0.0': ('post_mlp_layernorm',), 'pa0.0_pm0.0': ('post_attn_layernorm', 'post_mlp_layernorm')}
for seed in (1, 2, 3):
    b = build('pa1.0', seed)[1].state_dict()
    for arm, names in WANT.items():
        x = build(arm, seed)[1].state_dict()
        diff = {k for k in x if not torch.equal(x[k], b[k])}; want = {k for k in x if k.endswith(names)}
        ok = diff == want and len(want) == 6 * len(names) and all(torch.all(x[k] == 0) for k in want)
        print(seed, arm, 'changed', len(diff), 'OK' if ok else 'FAIL'); assert ok
T = 128
ATT, MLP = ('q_proj', 'k_proj', 'v_proj', 'o_proj'), ('gate_proj', 'up_proj', 'down_proj')
for arm, names in WANT.items():
    M, m = build(arm, 1, T); m = m.float()
    ids = torch.randint(0, M.CONFIG['vocab'], (T,), generator=torch.Generator().manual_seed(0))
    cos, sin = M.rope_tables(T, M.CONFIG['head_dim'], M.CONFIG['rope_theta'], 'cpu')
    cu = torch.tensor([0, T], dtype=torch.int32)
    h = m.hidden(ids, cos, sin, cu, T).float()
    loss = torch.nn.functional.cross_entropy(m.lm_head(h)[:-1], ids[1:]); loss.backward()
    zero_branch = all(float(p.grad.abs().max()) == 0 for n_, p in m.named_parameters() if p.grad is not None and p.dim() == 2 and
                      any((nm == 'post_attn_layernorm' and n_.split('.')[-2] in ATT or nm == 'post_mlp_layernorm' and n_.split('.')[-2] in MLP) for nm in names))
    gain_grad = min(float(blk_p.grad.abs().max()) for n_, blk_p in m.named_parameters() if n_.endswith(names))
    emb_only = True
    if len(names) == 2:
        e = M.rms_norm(m.embed(ids).to(torch.bfloat16), m.norm, M.CONFIG['eps']).float(); emb_only = torch.allclose(h, e, atol=1e-2)
    ok = torch.isfinite(loss) and zero_branch and gain_grad > 0 and emb_only
    print(arm, 'loss %.4f' % float(loss), 'branch matrices zero grad', zero_branch, 'min gain grad %.2e' % gain_grad, 'embedding only', emb_only, 'OK' if ok else 'FAIL'); assert ok
sys.path.insert(0, '/scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init'); sys.path.insert(0, f'{R}/pa1.0'); t = mod(f'{R}/pa1.0/train.py', 'train_zero')
P = torch.randn(4, 64, 128); G = torch.zeros_like(P)
t.clip_([G], 1.0); U = t.newton_schulz(G); newP = t.norm_preserving(P, U, 0.02)
ok = torch.isfinite(U).all() and torch.allclose(newP, P, atol=1e-6)
print('MuonH on a zero gradient: finite', bool(torch.isfinite(newP).all()), 'unchanged', bool(torch.allclose(newP, P, atol=1e-6)), 'OK' if ok else 'FAIL'); assert ok
print('ALL OK')
