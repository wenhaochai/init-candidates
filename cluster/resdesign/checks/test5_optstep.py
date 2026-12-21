"""Test 5: one optimizer step on CPU for every design (tiny config: 2 layers, hidden 64, 4 heads, vocab 256, seq 16)
through the arm's own train.py (MuonH + AdamH + Adam + the design's Adam with eps 1e-8): finite loss before and after,
every parameter group as specified (routing parameters only in adam_new with eps 1e-8; no 2-D routing tensor in MuonH;
LayerScales in the 1-D Adam group with eps 1e-20). Then the per-group parameter counts at the 130m config."""
import os, sys, math, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _load import model_and_train, batch  # noqa: E402
torch.set_num_threads(2)
ARCHS = ("preln", "lns", "deepnorm", "keel", "hc", "mhc", "attnres", "attnres_block")
rows = []
for arch in ARCHS:
    M, T = model_and_train(os.path.join(HERE, "..", f"{arch}_ls0.25"))
    c = dict(M.CONFIG, vocab=256, hidden=64, inter=128, layers=2, heads=4, kv_heads=4, head_dim=16, seq_len=16)
    m = M.Qwen3(c); m.init_weights(1)
    opt = T.MuonH(m)
    names = {id(p): n for n, p in m.named_parameters()}
    new = [names[id(p)] for p in opt.new_params]
    assert all(M.is_new_param(n) for n in new) and not any(M.is_new_param(names[id(p)]) for p in opt.muon + opt.adam_params)
    assert all(".ls_" not in n for n in new) and {n for n in names.values() if ".ls_" in n} <= {names[id(p)] for p in opt.adam_params}
    assert all(p.ndim == 2 for p in opt.muon)
    if arch in ("hc", "mhc", "attnres", "attnres_block"):
        assert opt.adam_new is not None and opt.adam_new.defaults["eps"] == 1e-8 and len(new) > 0
    else:
        assert opt.adam_new is None and not new
    assert opt.adam.defaults["eps"] == 1e-20
    before = {k: v.clone() for k, v in m.state_dict().items()}
    losses = []
    for step in range(2):
        ids, flat, cos, sin, cu, mx = batch(M, c, 2, 16, 10 + step)
        w = torch.ones(2, 16); w[:, -1] = 0
        gW = torch.zeros_like(m.lm_head.weight)
        h = m.hidden(flat, cos, sin, cu, mx)
        loss = T.ChunkedCE.apply(h, m.lm_head.weight, torch.roll(flat, -1), w.flatten(), 16, gW)
        loss.backward(); m.lm_head.weight.grad = gW
        st = opt.step(0.02, 0.008)
        for p in m.parameters():
            p.grad = None
        losses.append(float(loss))
    after = m.state_dict()
    moved_new = sum(not torch.equal(before[n], after[n]) for n in new)
    moved_ls = sum(not torch.equal(before[n], after[n]) for n in after if ".ls_" in n)
    assert all(math.isfinite(x) for x in losses) and all(torch.isfinite(v).all() for v in after.values())
    print(f"{arch:14s} loss {losses[0]:.4f} -> {losses[1]:.4f}; stats {sorted(st)}; adam_new tensors {len(new)} "
          f"(moved {moved_new}), LayerScales moved {moved_ls}/{2 * c['layers']}  OK", flush=True)
    # 130m counts (no forward)
    mf = M.Qwen3(dict(M.CONFIG)); of = T.MuonH(mf)
    rows.append((arch, of.counts, sum(p.numel() for p in mf.parameters())))
print("\nparameter counts per group at the 130m config (depth_arch, muonh, adamh_head, adam, adam_new, of which LayerScale in adam, total):")
for arch, cnt, tot in rows:
    print(f"  {arch:14s} {cnt['muonh']:>11,} {cnt['adamh_head']:>11,} {cnt['adam']:>11,} {cnt['adam_new']:>8,} {cnt['layer_scale']:>7,} {tot:>12,}")
print("ALL OK")
