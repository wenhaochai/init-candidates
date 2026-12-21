"""Gate test 3: in sandwich the post-attention RMSNorm removes a uniform gate c. Same seed and tokens (130m widths,
6 layers, vocab 1024, 2 x 256 tokens, seed 2). The gate arm's model is run with its gate replaced by the uniform value c
(sandwich_g1_pa1.0 with W_g = 0, i.e. c = 0.5; and the const gate with theta = logit(c) for c in 0.9, 0.5, 0.25, 0.1,
0.01) and compared, block by block, with the no-gate sandwich (src/; all shared tensors equal, gate test 1):
  (a) f32 compute (DT = float32) with RMSNorm eps 0: every block output equals the no-gate one up to f32 rounding;
  (b) f32 with the trained eps 1e-5 (report only): eps is the only place c survives, RMSNorm(c a) = a / sqrt(ms(a) +
      eps / c^2), so the difference grows as c rms(a) approaches sqrt(eps) = 3.2e-3; printed with rms(a) of the
      attention output per layer;
  (c) bf16 compute (the trained dtype), eps 1e-5 (report only): printed next to the bf16 rounding floor (bf16 vs f32,
      no gate);
  (d) contrast 1, preln with the same uniform c: the attention writes change by 1 - c (no norm after the write);
  (e) contrast 2, the g1 gate at init (input dependent): sandwich block outputs change.
Metric: max over the 6 block outputs and the final hidden state of |y_c - y_none|_2 / |y_none|_2."""
import math, os, sys, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _load import mod, batch  # noqa: E402
torch.set_num_threads(2)
Q = os.path.dirname(HERE)
CS = (0.9, 0.5, 0.25, 0.1, 0.01)


def outs(path, dt, gate=None, c=None, zero_wg=False, arch=None, eps=1e-5, rms_a=None):
    """Block outputs (sandwich: hook on Block; preln: the state after each layer's attention update via _TAP order)."""
    M = mod(path)
    M.DT = dt
    cfg = dict(M.CONFIG, vocab=1024, seq_len=256, eps=eps)
    if gate is not None:
        cfg["attn_gate"] = gate
    if arch is not None:
        cfg["depth_arch"] = arch
    m = M.Qwen3(cfg); m.init_weights(2)
    with torch.no_grad():
        for b in m.layers:
            if c is not None:
                b.attn_gate_theta.fill_(math.log(c / (1 - c)))
            if zero_wg:
                b.attn_gate_w.zero_()
    rec = []
    ids, flat, cos, sin, cu, mx = batch(M, cfg, 2, 256, 2)
    if m.arch == "sandwich":
        hs = [b.register_forward_hook(lambda mod_, inp, out: rec.append(out.float().clone())) for b in m.layers]
        if rms_a is not None:   # RMS of the attention output a = o_proj(o) that the post norm reads
            post = M._POST
            M._POST = lambda x, o, wo, *r: (rms_a.append(float(torch.nn.functional.linear(o.reshape(o.shape[0], -1).float(),
                                            wo.float()).pow(2).mean().sqrt())), post(x, o, wo, *r))[1]
        with torch.no_grad():
            h = m.hidden(flat, cos, sin, cu, mx)
        for x in hs:
            x.remove()
        if rms_a is not None:
            M._POST = post
    else:   # preln: record the attention write lam F of each layer (the update the norm does not see)
        M._TAP = lambda l, j, f, g: rec.append(g.float().clone()) if j == 0 else None
        with torch.no_grad():
            h = m.hidden(flat, cos, sin, cu, mx)
        M._TAP = None
    rec.append(h.float())
    return rec


def rel(a, b):
    return max(float((x - y).norm() / y.norm()) for x, y in zip(a, b))


SRC, G1, PRELN = f"{Q}/src/model.py", f"{Q}/sandwich_g1_pa1.0/model.py", f"{Q}/preln_ls1.0/model.py"
# (a) f32, eps 0
ref = outs(SRC, torch.float32, eps=0.0)
assert len(ref) == 7
e = rel(outs(G1, torch.float32, zero_wg=True, eps=0.0), ref)
line = [f"g1 with W_g=0 (c=0.5) {e:.1e}"]
assert e < 1e-5, e
for c in CS:
    e = rel(outs(SRC, torch.float32, gate="const", c=c, eps=0.0), ref)
    line.append(f"c={c} {e:.1e}")
    assert e < 1e-5, (c, e)
print("(a) sandwich f32, eps 0: max rel diff vs no gate: " + ", ".join(line), flush=True)
# (b) f32, eps 1e-5
ra = []
ref32 = outs(SRC, torch.float32, rms_a=ra)
e = rel(outs(G1, torch.float32, zero_wg=True), ref32)
line = [f"g1 with W_g=0 (c=0.5) {e:.1e}"]
for c in CS:
    e = rel(outs(SRC, torch.float32, gate="const", c=c), ref32)
    line.append(f"c={c} {e:.1e}")
print("(b) sandwich f32, eps 1e-5: max rel diff vs no gate: " + ", ".join(line), flush=True)
print("    rms(a) of the attention output per layer (no gate): " + " ".join(f"{x:.3f}" for x in ra), flush=True)
# (c) bf16, eps 1e-5
ref16 = outs(SRC, torch.bfloat16)
floor = rel(ref16, ref32)
e = rel(outs(G1, torch.bfloat16, zero_wg=True), ref16)
line = [f"g1 with W_g=0 (c=0.5) {e:.1e}"]
for c in CS:
    e = rel(outs(SRC, torch.bfloat16, gate="const", c=c), ref16)
    line.append(f"c={c} {e:.1e}")
print(f"(c) sandwich bf16, eps 1e-5: max rel diff vs no gate: " + ", ".join(line) + f"; bf16 floor (bf16 vs f32, no gate) {floor:.1e}", flush=True)
# (d) preln contrast
pref = outs(PRELN, torch.bfloat16)
line = []
for c in (0.5, 0.25, 0.1):
    e = rel(outs(SRC, torch.bfloat16, gate="const", c=c, arch="preln"), pref)
    line.append(f"c={c} {e:.3f}")
    assert e > 0.4, (c, e)
print("(d) preln bf16: max rel diff of the attention writes and final state vs no gate: " + ", ".join(line), flush=True)
# (e) g1 at init in sandwich
e = rel(outs(G1, torch.bfloat16), ref16)
print(f"(e) sandwich bf16, g1 at init (input-dependent gate): max rel diff of block outputs vs no gate {e:.3f}", flush=True)
assert e > 10 * floor
print("ALL OK")
