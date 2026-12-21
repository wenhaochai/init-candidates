"""Gate test 5: optimizer groups and one CPU step for every gate arm, through the arm's own train.py (tiny config: 2
layers, hidden 64, 4 heads x 16, vocab 256, seq 16; 2 steps). W_g (g1) is in MuonH (batched with q_proj's shape) and in
no Adam group; theta (const) is in the 1-D Adam group (eps 1e-20, no weight decay) and not in adam_new. Losses are
finite, W_g and theta move, MuonH keeps |W_g|_F (norm-preserving step). Then the per-group parameter counts at the 130m
config against the no-gate arm. Last, CPU inductor: torch.compile(gate_g1 / gate_const) equals eager in f32 (values and
gradients)."""
import math, os, sys, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _load import model_and_train, batch  # noqa: E402
torch.set_num_threads(2)
Q = os.path.dirname(HERE)
ARMS = (("preln_g1_ls1.0", "preln_ls1.0"), ("preln_const_ls1.0", "preln_ls1.0"), ("preln_g1_ls0.25", "preln_ls0.25"),
        ("sandwich_g1_pa1.0", "src"), ("sandwich_g1_pa0.25", "src"))
for arm, ref in ARMS:
    M, T = model_and_train(f"{Q}/{arm}")
    gate = M.CONFIG["attn_gate"]
    c = dict(M.CONFIG, vocab=256, hidden=64, inter=128, layers=2, heads=4, kv_heads=4, head_dim=16, seq_len=16)
    m = M.Qwen3(c); m.init_weights(1)
    opt = T.MuonH(m)
    names = {id(p): n for n, p in m.named_parameters()}
    gnames = [n for n in names.values() if "attn_gate" in n]
    assert len(gnames) == 2
    muon = {names[id(p)] for p in opt.muon}
    adam = {names[id(p)] for p in opt.adam_params}
    new = {names[id(p)] for p in opt.new_params}
    if gate == "g1":
        assert set(gnames) <= muon and not set(gnames) & (adam | new)
        key = tuple(sorted(m.layers[0].attn_gate_w.shape))
        grp = {names[id(opt.muon[i])] for i in opt.groups[key]}
        assert set(gnames) <= grp and "layers.0.q_proj.weight" in grp
    else:
        assert set(gnames) <= adam and not set(gnames) & (muon | new)
    assert opt.adam.defaults["eps"] == 1e-20 and opt.adam.defaults["weight_decay"] == 0.0 and opt.adam_new is None
    before = {k: v.clone() for k, v in m.state_dict().items()}
    losses = []
    for step in range(2):
        ids, flat, cos, sin, cu, mx = batch(M, c, 2, 16, 10 + step)
        w = torch.ones(2, 16); w[:, -1] = 0
        gW = torch.zeros_like(m.lm_head.weight)
        h = m.hidden(flat, cos, sin, cu, mx)
        loss = T.ChunkedCE.apply(h, m.lm_head.weight, torch.roll(flat, -1), w.flatten(), 16, gW)
        loss.backward(); m.lm_head.weight.grad = gW
        assert all(m.get_parameter(n).grad is not None and float(m.get_parameter(n).grad.abs().sum()) > 0 for n in gnames)
        opt.step(0.02, 0.008)
        for p in m.parameters():
            p.grad = None
        losses.append(float(loss))
    after = m.state_dict()
    assert all(math.isfinite(x) for x in losses) and all(torch.isfinite(v).all() for v in after.values())
    assert all(not torch.equal(before[n], after[n]) for n in gnames)
    extra = ""
    if gate == "g1":
        fr = [float(after[n].norm() / before[n].norm()) for n in gnames]
        assert all(abs(x - 1) < 1e-4 for x in fr)
        extra = "|W_g|_F after / before " + " ".join(f"{x:.6f}" for x in fr)
    else:
        extra = "sigmoid(theta) after 2 steps: mean " + " ".join(f"{float(after[n].sigmoid().mean()):.4f}" for n in gnames)
    mf = M.Qwen3(dict(M.CONFIG)); of = T.MuonH(mf)
    Mr, Tr = model_and_train(f"{Q}/{ref}")
    mr = Mr.Qwen3(dict(Mr.CONFIG)); orr = Tr.MuonH(mr)
    d = {k: of.counts[k] - orr.counts[k] for k in of.counts}
    print(f"{arm:20s} gate {gate:5s}: in {'MuonH' if gate == 'g1' else 'Adam (eps 1e-20)'}; loss {losses[0]:.4f} -> "
          f"{losses[1]:.4f}; {extra}; 130m counts {of.counts}; minus {ref}: {d}  OK", flush=True)
    want = {"muonh": 6 * 512 * 512, "adam": 0} if gate == "g1" else {"muonh": 0, "adam": 6 * 512}
    assert all(d[k] == v for k, v in want.items()) and d["adam_new"] == 0 and d["adamh_head"] == 0

# torch.compile vs eager (CPU inductor, f32)
import importlib
M, _ = model_and_train(f"{Q}/preln_g1_ls1.0")
M.DT = torch.float32
g = torch.Generator().manual_seed(0)
o = torch.randn(64, 8, 64, generator=g, requires_grad=True)
x = torch.randn(64, 512, generator=g, requires_grad=True)
ln = torch.rand(512, generator=g).add(0.5).requires_grad_()
sc = torch.tensor(0.7)
wg = (torch.randn(512, 512, generator=g) / 512 ** 0.5).requires_grad_()
th = torch.randn(512, generator=g).requires_grad_()
for name, f, args in (("gate_g1", M.gate_g1, (o, x, ln, sc, wg, 1e-5)), ("gate_g1 no norm", M.gate_g1, (o, x, None, None, wg, 1e-5)),
                      ("gate_const", M.gate_const, (o, th))):
    fc = torch.compile(f)
    res = []
    for fn in (f, fc):
        for a in args:
            if isinstance(a, torch.Tensor) and a.requires_grad:
                a.grad = None
        y = fn(*args)
        (y * torch.linspace(-1, 1, y.numel()).view_as(y)).sum().backward()
        res.append((y.detach().clone(), [a.grad.clone() for a in args if isinstance(a, torch.Tensor) and a.requires_grad]))
    ey = float((res[0][0] - res[1][0]).norm() / res[0][0].norm())
    eg = max(float((a - b).norm() / a.norm()) for a, b in zip(res[0][1], res[1][1]))
    print(f"compile {name}: rel error value {ey:.1e}, worst gradient {eg:.1e}")
    assert ey < 1e-5 and eg < 1e-4
print("ALL OK")
