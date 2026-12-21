"""Gate test 2: preln_const_ls1.0 at init. The gate is sigmoid(0) = 0.5 for every channel, so the attention output o_proj
reads is exactly 0.5 x the SDPA output in all 6 layers (bf16, bitwise), and at layer 0 (same input) it is exactly 0.5 x
the no-gate arm's (preln_ls1.0) SDPA output; the layer-0 branch output F = o_proj(.) is then exactly 0.5 x the no-gate F.
130m widths, 6 layers, vocab 1024, 2 x 256 tokens, seeds 1-3.
Two follow-ups for the comparison arms:
  - preln_const_ls1.0 and preln_ls0.5 are the same function at init: the bf16 logits are bit-identical (a factor 0.5 on
    o before o_proj, or on F = o_proj(o) after it, is exact in floating point). They differ only in training: theta
    (sigmoid, 512 channels of o, before o_proj) vs ls_attn (linear, 512 channels of the residual, after o_proj).
  - preln_g1_ls1.0 at init: the layer-0 attention branch F = o_proj(o * gate) has RMS ratio r to the no-gate F
    (printed; sqrt(E[gate^2]) = sqrt(0.5^2 + SD^2) if gate and o were independent)."""
import os, sys, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _load import mod, batch  # noqa: E402
torch.set_num_threads(2)
Q = os.path.dirname(HERE)


def record(M, seed):
    c = dict(M.CONFIG, vocab=1024, seq_len=256)
    m = M.Qwen3(c); m.init_weights(seed)
    rec = {"att": [], "gate": {}, "F": {}}
    att = M.attend
    M.attend = lambda *a: (lambda o: (rec["att"].append(o.clone()), o)[1])(att(*a))
    M._GTAP = lambda l, o, og: rec["gate"].__setitem__(l, (o.clone(), og.clone()))
    M._TAP = lambda l, j, f, g: rec["F"].__setitem__((l, j), f.clone())
    ids, flat, cos, sin, cu, mx = batch(M, c, 2, 256, seed)
    with torch.no_grad():
        m.hidden(flat, cos, sin, cu, mx)
    M.attend, M._GTAP, M._TAP = att, None, None
    return m, rec


rn_all = {}
for seed in (1, 2, 3):
    mc, rc = record(mod(f"{Q}/preln_const_ls1.0/model.py"), seed)
    mn, rn = record(mod(f"{Q}/preln_ls1.0/model.py"), seed)
    rn_all[seed] = rn
    assert all(bool((torch.sigmoid(b.attn_gate_theta) == 0.5).all()) for b in mc.layers)
    assert len(rc["gate"]) == 6 and not rn["gate"]
    for l in range(6):
        o, og = rc["gate"][l]
        assert o.dtype == og.dtype == torch.bfloat16 and torch.equal(o, rc["att"][l])
        assert torch.equal(og, o.reshape(o.shape[0], -1) * 0.5), l
    on0 = rn["att"][0]
    assert torch.equal(rc["gate"][0][1], on0.reshape(on0.shape[0], -1) * 0.5)
    assert torch.equal(rc["F"][(0, 0)], rn["F"][(0, 0)] * 0.5)
    r = [float(rc["F"][(l, 0)].float().norm() / rn["F"][(l, 0)].float().norm()) for l in range(6)]
    print(f"seed {seed}: gated o == 0.5 x o in all 6 layers (bitwise); layer 0: gated o == 0.5 x no-gate o, F == 0.5 x "
          f"no-gate F (bitwise); |F_attn| ratio const / no-gate per layer: {' '.join(f'{x:.4f}' for x in r)}", flush=True)
for seed in (1, 2, 3):
    lo = []
    for arm in ("preln_const_ls1.0", "preln_ls0.5"):
        M = mod(f"{Q}/{arm}/model.py")
        c = dict(M.CONFIG, vocab=1024, seq_len=256)
        m = M.Qwen3(c); m.init_weights(seed)
        ids, *_ = batch(M, c, 2, 256, seed)
        lo.append(M._M(m, None, "cpu", 256).logits(ids))
    assert torch.equal(lo[0], lo[1])
    mg, rg = record(mod(f"{Q}/preln_g1_ls1.0/model.py"), seed)
    r0 = float(rg["F"][(0, 0)].float().pow(2).mean().sqrt() / rn_all[seed]["F"][(0, 0)].float().pow(2).mean().sqrt())
    o, og = rg["gate"][0]
    gate = og.float() / o.reshape(o.shape[0], -1).float()
    gate = gate[o.reshape(o.shape[0], -1).abs() > 1e-3]
    print(f"seed {seed}: logits preln_const_ls1.0 == preln_ls0.5 (bitwise); preln_g1_ls1.0 layer-0 |F_attn| RMS ratio to "
          f"no gate {r0:.4f} (gate mean {float(gate.mean()):.3f}, sqrt(E[gate^2]) {float(gate.pow(2).mean().sqrt()):.3f})", flush=True)
print("ALL OK")
