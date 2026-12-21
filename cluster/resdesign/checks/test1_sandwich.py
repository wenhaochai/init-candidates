"""Test 1: depth_arch="sandwich" (src/, the default) is bit-identical to the base qwen3_gain/src at the same seed: the
same state dict (names, order, values; no LayerScale), the same bf16 forward (hidden states and logits), and, through
train.py, the same optimizer groups and the same weights after one MuonH step (CPU, reduced vocab)."""
import os, sys, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _load import model_and_train, batch  # noqa: E402
torch.set_num_threads(2)
BASE = os.path.join(HERE, "..", "..", "qwen3_gain", "src")
NEW = os.path.join(HERE, "..", "src")
Mb, Tb = model_and_train(BASE)
Mn, Tn = model_and_train(NEW)
assert Mn.CONFIG["depth_arch"] == "sandwich" and {k: v for k, v in Mn.CONFIG.items() if k in Mb.CONFIG} == Mb.CONFIG
for seed in (1, 2, 3):
    cb, cn = dict(Mb.CONFIG, seq_len=512), dict(Mn.CONFIG, seq_len=512)
    b, n = Mb.Qwen3(cb), Mn.Qwen3(cn)
    b.init_weights(seed), n.init_weights(seed)
    sb, sn = b.state_dict(), n.state_dict()
    assert list(sb) == list(sn), "parameter names / order differ"
    assert all(torch.equal(sb[k], sn[k]) for k in sb), "init values differ"
    assert not any(".ls_" in k or Mn.is_new_param(k) for k in sn), "sandwich has a LayerScale or a routing parameter"
    ids, flat, cos, sin, cu, mx = batch(Mn, cn, 2, 256, seed)
    with torch.no_grad():
        hb, hn = b.hidden(flat, cos, sin, cu, mx), n.hidden(flat, cos, sin, cu, mx)
        lb = Mb._M(b, None, "cpu", 512).logits(ids)
        ln = Mn._M(n, None, "cpu", 512).logits(ids)
    assert hb.dtype == hn.dtype == torch.bfloat16 and torch.equal(hb, hn) and torch.equal(lb, ln)
    print(f"seed {seed}: state dict ({len(sn)} tensors) and bf16 forward (hidden, logits) bit-identical")

# one optimizer step through each train.py (reduced vocab so CPU is quick; groups and step code are the trainer's)
c = dict(Mb.CONFIG, vocab=2048, seq_len=128)
res = []
for M, T in ((Mb, Tb), (Mn, Tn)):
    m = M.Qwen3(dict(c)); m.init_weights(7)
    opt = T.MuonH(m)
    ids, flat, cos, sin, cu, mx = batch(M, c, 2, 128, 7)
    w = torch.ones(2, 128); w[:, -1] = 0
    gW = torch.zeros_like(m.lm_head.weight)
    h = m.hidden(flat, cos, sin, cu, mx)
    loss = T.ChunkedCE.apply(h, m.lm_head.weight, torch.roll(flat, -1), w.flatten(), 64, gW)
    loss.backward(); m.lm_head.weight.grad = gW
    st = opt.step(0.02, 0.008)
    groups = [[tuple(p.shape) for p in opt.muon], [tuple(p.shape) for p in opt.adam_params]]
    res.append((float(loss), {k: v.clone() for k, v in m.state_dict().items()}, groups, st))
(lb, sb, gb, stb), (ln, sn, gn, stn) = res
assert gb == gn and lb == ln and all(torch.equal(sb[k], sn[k]) for k in sb)
assert all(torch.equal(stb[k], stn[k]) for k in stb) and set(stn) == set(stb)   # no gnorm_adam_new for sandwich
print(f"one MuonH step: loss {ln:.6f} equal, same groups (muon {len(gn[0])}, adam {len(gn[1])} tensors), weights after the step bit-identical")
print("ALL OK")
