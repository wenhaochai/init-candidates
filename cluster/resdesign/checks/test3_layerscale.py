"""Test 3: in every design, at init, LS_ATTN scales each attention branch output exactly where it joins the state.
Hook: model._TAP(layer, j, F, lam F) is called with the branch output F and the value lam F that the design then adds /
writes / stores (the state update reads that same tensor). For every arm <arch>_ls<g> against <arch>_ls1.0 (same seed,
same tokens; 130m widths, 6 layers, vocab 1024):
  (a) within an arm: every attention join == g * F exactly, every MLP join == F exactly (LS_MLP = 1), all 12 sublayers;
  (b) layer 0: the attention branch output F is identical across arms (its input is the embedding), so the join is
      exactly g times the ls1.0 join; the layer-0 MLP keeps LayerScale 1 (its join is its own F).
(Later layers' F differ across arms, since their inputs carry the scaled write.)"""
import os, sys, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _load import mod, batch  # noqa: E402
torch.set_num_threads(2)
ARCHS = ("preln", "lns", "deepnorm", "keel", "hc", "mhc", "attnres", "attnres_block")
GAINS = (2.0, 0.5, 0.25, 0.125)


def taps(M, seed=5):
    c = dict(M.CONFIG, vocab=1024, seq_len=128)
    m = M.Qwen3(c); m.init_weights(seed)
    rec = {}
    M._TAP = lambda l, j, f, g: rec.__setitem__((l, j), (f.clone(), g.clone()))
    ids, flat, cos, sin, cu, mx = batch(M, c, 2, 128, seed)
    with torch.no_grad():
        m.hidden(flat, cos, sin, cu, mx)
    M._TAP = None
    assert len(rec) == 2 * c["layers"]
    assert all(bool((b.ls_mlp == 1).all()) and bool((b.ls_attn == M.LS_ATTN).all()) for b in m.layers)
    return rec


for arch in ARCHS:
    ref = taps(mod(os.path.join(HERE, "..", f"{arch}_ls1.0", "model.py")))
    for (l, j), (f, g) in ref.items():
        assert torch.equal(g, f)
    out = []
    for gval in GAINS:
        M = mod(os.path.join(HERE, "..", f"{arch}_ls{gval}", "model.py"))
        assert M.LS_ATTN == gval and M.CONFIG["depth_arch"] == arch
        rec = taps(M)
        for (l, j), (f, g) in rec.items():
            assert torch.equal(g, f * gval if j == 0 else f), (arch, gval, l, j)
        f0, g0 = rec[(0, 0)]
        assert torch.equal(f0, ref[(0, 0)][0]) and torch.equal(g0, ref[(0, 0)][1] * gval)
        r = (g0.float().norm() / ref[(0, 0)][1].float().norm()).item()
        out.append(f"{gval}->{r:.4f}")
    print(f"{arch:14s} attention joins = g F and MLP joins = F at all 12 sublayers; layer-0 attention join ratio vs ls1.0: {' '.join(out)}  OK")
print("ALL OK")
