"""Test 4, PyTorch side: load every checks/jax_ref/<case>.npz (from jax_dump.py), copy the JAX weights into the PyTorch
port (LayerScale = 1, which the JAX code does not have), run model.hidden in float32 on the same tokens and compare
the final hidden state: relative L2 error and max abs diff. Also checks the port's own init against the JAX init facts
(new-parameter values, deepnorm / hc / mhc weight scales).

  ssh della-vis1; cd qwen3_resdesign; nice -n 19 $SLOWRUN_PY -B checks/jax_xcheck.py
"""
import ast, glob, math, os, sys
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import model as M  # noqa: E402
torch.set_num_threads(2)
M.DT = torch.float32
L, D, HEADS, HD, I, V, T, B = 2, 64, 4, 16, 128, 256, 16, 2
TOL = 1e-2
worst = 0.0
for f in sorted(glob.glob(os.path.join(HERE, "jax_ref", "*.npz"))):
    z = np.load(f)
    tag = os.path.basename(f)[:-4]
    arch = tag.rsplit("_", 1)[0].split("_attnres_blocks")[0]
    extra = ast.literal_eval(str(z["extra"]))
    c = dict(M.CONFIG, vocab=V, hidden=D, inter=I, layers=L, heads=HEADS, kv_heads=HEADS, head_dim=HD, seq_len=T,
             depth_arch=arch, **extra)
    m = M.Qwen3(c)
    m.init_weights(0)
    sd = {k[2:]: torch.from_numpy(z[k]) for k in z.files if k.startswith("w:")}
    own = m.state_dict()
    missing = sorted(set(own) - set(sd))
    assert all(".ls_" in k for k in missing), missing   # only the LayerScales are not in the JAX model
    assert not (set(sd) - set(own)), set(sd) - set(own)
    for k in missing:
        sd[k] = torch.ones_like(own[k])
    m.load_state_dict(sd, strict=True)
    ids = torch.from_numpy(z["tokens"]).long()
    cu, mx = M.doc_boundaries(ids)
    cos, sin = M.rope_tables(T, HD, c["rope_theta"], "cpu")
    with torch.no_grad():
        h = m.hidden(ids.flatten(), cos.repeat(B, 1), sin.repeat(B, 1), cu, mx).double().numpy()
    ref = z["hidden"].astype(np.float64)
    rel = np.linalg.norm(h - ref) / np.linalg.norm(ref)
    worst = max(worst, rel)
    print(f"{tag:42s} rel L2 {rel:.2e}  max abs {np.abs(h - ref).max():.2e}  {'OK' if rel < TOL else 'FAIL'}", flush=True)
print(f"worst rel L2 {worst:.2e} (tolerance {TOL})")
assert worst < TOL

# the port's init against the JAX init facts (jax_dump.py FACT lines; L = 2 there, here the 130m L = 6 as well)
for Lc in (2, 6):
    base = M.Qwen3(dict(M.CONFIG, vocab=V, hidden=D, inter=I, layers=Lc, heads=HEADS, kv_heads=HEADS, head_dim=HD, seq_len=T, depth_arch="preln"))
    base.init_weights(3)
    for arch, want in (("deepnorm", dict(q=1, k=1, v=(8 * Lc) ** -0.25, o=(8 * Lc) ** -0.25, gate=(8 * Lc) ** -0.25, up=(8 * Lc) ** -0.25, down=(8 * Lc) ** -0.25)),
                       ("hc", dict(q=1, k=1, v=1, o=0.5, gate=1, up=1, down=0.5)), ("mhc", dict(q=1, k=1, v=1, o=0.5, gate=1, up=1, down=0.5))):
        m = M.Qwen3(dict(base.c, depth_arch=arch))
        m.init_weights(3)
        for i in range(Lc):
            for nm, r in want.items():
                a, b = getattr(base.layers[i], nm + "_proj").weight, getattr(m.layers[i], nm + "_proj").weight
                assert torch.allclose(b, a * r, rtol=1e-6, atol=0), (arch, nm)
        print(f"init L={Lc} {arch}: weight scales", {k: round(v, 4) for k, v in want.items()}, "OK")
    m = M.Qwen3(dict(base.c, depth_arch="hc")); m.init_weights(3)
    for blk in m.layers:
        for p in blk.hyper:
            assert all(float(t.abs().max()) == 0 for t in (p.read, p.res, p.write, p.w_read, p.w_res, p.w_write))
            assert torch.equal(p.scale, torch.full((2,), 0.01))
    m = M.Qwen3(dict(base.c, depth_arch="mhc")); m.init_weights(3)
    for blk in m.layers:
        for p in blk.hyper:
            assert float(p.phi.abs().max()) == 0 and float(p.bias.abs().max()) == 0 and torch.equal(p.gain, torch.full((3,), 0.01))
    for arch in ("attnres", "attnres_block"):
        m = M.Qwen3(dict(base.c, depth_arch=arch)); m.init_weights(3)
        assert all(float(b.query.abs().max()) == 0 and bool((b.key_gain == 1).all()) for b in m.layers)
        assert float(m.final_query.abs().max()) == 0 and bool((m.final_key_gain == 1).all())
    print(f"init L={Lc}: hc offsets/projections 0, scales 0.01; mhc phi/bias 0, gains 0.01; attnres queries 0, key gains 1 OK")
print("ALL OK")
