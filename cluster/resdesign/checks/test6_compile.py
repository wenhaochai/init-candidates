"""Extra test: the torch.compile path the trainer uses (model.compile_blocks) gives the same forward and gradients as
eager for every design (CPU inductor, tiny config), so the compiled graphs (lists of sources in attnres, per-sublayer
constants passed as tensors) carry no tracing error. The pass/fail test is in float32 (model.DT = float32), where the two
must agree to float rounding; the bf16 numbers are printed for information (inductor keeps float32 inside a fused kernel
where eager rounds every op to bf16, so small gradients of routing parameters differ by bf16 noise). GPU speed is not
measured here."""
import os, sys, time, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _load import mod, batch  # noqa: E402
torch.set_num_threads(2)
ARCHS = sys.argv[1:] or ["preln", "lns", "deepnorm", "keel", "hc", "mhc", "attnres", "attnres_block"]


def run(M, arch, seed=3):
    c = dict(M.CONFIG, vocab=256, hidden=64, inter=128, layers=3, heads=4, kv_heads=4, head_dim=16, seq_len=64, depth_arch=arch)
    m = M.Qwen3(c); m.init_weights(seed)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():   # random routing / gains so nothing is at a symmetric point
        for n, p in m.named_parameters():
            if p.ndim <= 3 and (M.is_new_param(n) or p.ndim == 1):
                p.add_(0.1 * torch.randn(p.shape, generator=g))
    ids, flat, cos, sin, cu, mx = batch(M, c, 2, 64, seed)
    h = m.hidden(flat, cos, sin, cu, mx)
    (h.float().pow(2).mean() + h.float().mean()).backward()
    return h.detach().float(), {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}


ok = True
for arch in ARCHS:
    out = []
    for dt, th, tg in ((torch.float32, 1e-4, 1e-3), (torch.bfloat16, None, None)):
        E = mod(os.path.join(HERE, "..", "src", "model.py"))
        C = mod(os.path.join(HERE, "..", "src", "model.py"))
        E.DT = C.DT = dt
        C.compile_blocks()
        he, ge = run(E, arch)
        t = time.time()
        hc_, gc = run(C, arch)
        rel_h = ((hc_ - he).norm() / he.norm()).item()
        rg = {k: ((gc[k].float() - ge[k].float()).norm() / ge[k].float().norm().clamp(min=1e-30)).item() for k in ge}
        kw = max(rg, key=rg.get)
        if th is not None:
            g32 = ge
        else:   # bf16: distance of the eager and the compiled gradient of that tensor to the float32 gradient
            d32 = lambda g: ((g[kw].float() - g32[kw]).norm() / g32[kw].norm().clamp(min=1e-30)).item()  # noqa: E731
            kw_note = f"; vs f32: eager {d32(ge):.1e}, compiled {d32(gc):.1e}"
        good = th is None or (rel_h < th and rg[kw] < tg)
        ok &= good
        out.append(f"{str(dt)[6:]}: hidden rel {rel_h:.1e}, worst grad rel {rg[kw]:.1e} ({kw}{'' if th is not None else kw_note}), {time.time() - t:.0f} s" + ("" if th is None else (" OK" if good else " FAIL")))
    print(f"{arch:14s} compiled vs eager | " + " | ".join(out), flush=True)
assert ok
print("ALL OK")
