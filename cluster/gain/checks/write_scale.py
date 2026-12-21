"""Branch write sizes at init (CPU), Qwen3 130m base vs Inkling 130m reference init, seeds 1-3.

Per layer: RMS of the stream entering the block, of the attention write, of the MLP write (per-token RMS, mean over
tokens). Qwen3: writes taken as differences of the stream (x + a, then + m) via a block_post wrapper. Inkling: the
outputs of _ATTN_POST / _MLP_POST (after SublayerScale), and the block input (the intra-block partial sum).
Data: 4 windows of 512 tokens from each model's own train data (Qwen3 dev train split; Inkling store source b1)."""
import importlib.util, sys, json
import numpy as np, torch
torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
ROOT = '/scratch/gpfs/KARTHIKN/wc9403/project/nanotb-init'
B, T = 4, 512
rms = lambda t: float(t.float().pow(2).mean(-1).sqrt().mean())
out = {}

# ---------------- Qwen3 ----------------
def mod(p, n):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
Q = mod(f'{ROOT}/docs/init/qwen3_gain/src/model.py', 'q3')
tok = np.memmap('/scratch/gpfs/KARTHIKN/wc9403/marin_store_big/nanotb_public/dev/train/tokens.bin', dtype=np.uint32, mode='r')
st = np.random.default_rng(7).integers(0, len(tok) - T - 1, B)
ids = torch.from_numpy(np.stack([np.asarray(tok[s:s + T]).astype(np.int64) for s in st]))
cu, ml = Q.doc_boundaries(ids)
rec = []
orig_bp = Q.block_post
def bp(x, o, wo, ln_pa, ln, wg, wu, wd, ln_pm, eps, *a, **k):
    y_attn_only = orig_bp(x, o, wo, ln_pa, ln, wg, wu, torch.zeros_like(wd), ln_pm, eps, *a, **k)  # MLP write = 0
    y = orig_bp(x, o, wo, ln_pa, ln, wg, wu, wd, ln_pm, eps, *a, **k)
    rec.append(dict(stream=rms(x), attn=rms(y_attn_only.float() - x.float()), mlp=rms(y.float() - y_attn_only.float())))
    return y
Q._POST = bp
out['qwen3'] = {}
for seed in (1, 2, 3):
    rec.clear()
    cfg = dict(Q.CONFIG, seq_len=T)
    m = Q.Qwen3(cfg); m.init_weights(seed)
    rope = Q.rope_tables(T, cfg['head_dim'], cfg['rope_theta'], 'cpu')
    cos, sin = rope[0][:T].repeat(B, 1), rope[1][:T].repeat(B, 1)
    with torch.no_grad():
        m.hidden(ids.flatten(), cos, sin, cu, ml)
    out['qwen3'][seed] = list(rec)

# ---------------- Inkling ----------------
sys.path.insert(0, f'{ROOT}/docs/init/package/overlay/nanotb')
import init_common as IC
store = '/scratch/gpfs/KARTHIKN/wc9403/marin_store_big/nanotb_overtrain_inkling'
model, mcfg, ctok = IC.build_model(f'{ROOT}/nanosft/init/ink', f'{store}/custom_tok.json', '130m', device='cpu')
M = sys.modules['model']
d = f'{store}/all/b1'
off = np.load(f'{d}/offsets.npy'); n_t = int(off[-1, 1])
itok = np.memmap(f'{d}/tokens.u16', dtype=np.uint16, mode='r', shape=(n_t,))
st = np.random.default_rng(7).integers(0, n_t - T - 1, B)
iids = torch.from_numpy(np.concatenate([np.asarray(itok[s:s + T]).astype(np.int64) for s in st]))
icu = torch.arange(0, B * T + 1, T, dtype=torch.int32)
irec = []
oa, om = M._ATTN_POST, M._MLP_POST
def ap(*a, **k):
    y = oa(*a, **k); irec[-1]['attn'] = rms(y); return y
def mp(*a, **k):
    y = om(*a, **k); irec[-1]['mlp'] = rms(y); return y
M._ATTN_POST, M._MLP_POST = ap, mp
of = M.Block.forward
def bf(self, hidden_states, normed_blocks, messages, meta):
    irec.append(dict(layer=self.layer_idx if hasattr(self, 'layer_idx') else len(irec), boundary=bool(self.is_block_boundary),
                     stream=rms(hidden_states)))
    return of(self, hidden_states, normed_blocks, messages, meta)
M.Block.forward = bf
out['inkling'] = {}
for seed in (1, 2, 3):
    irec.clear()
    IC.reference_init(model, seed)
    with torch.no_grad():
        model.hidden(iids, icu, T)
    out['inkling'][seed] = list(irec)
    scales = [(float(b.post_attn_scale.mean()), float(b.post_mlp_scale.mean())) for b in model.layers]
print(json.dumps(out))
print('inkling scales', scales[0])
