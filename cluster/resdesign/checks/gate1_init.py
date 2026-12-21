"""Gate test 1: every non-gate tensor of each gate arm equals its no-gate arm at the same seed (130m config, seeds 1-3);
the only extra tensors are the gate's (layers.<l>.attn_gate_w of shape (512, 512) for g1, layers.<l>.attn_gate_theta
of length 512 for const), and the non-gate tensors keep their names and order. W_g is drawn like q_proj (truncated normal
/ sqrt(512)) after every other draw: its std matches q_proj's, and it differs from every other tensor."""
import os, sys, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _load import mod  # noqa: E402
torch.set_num_threads(2)
Q = os.path.dirname(HERE)
G = os.path.join(Q, "..", "qwen3_gain")
PAIRS = (("preln_g1_ls1.0", f"{Q}/preln_ls1.0"), ("preln_const_ls1.0", f"{Q}/preln_ls1.0"),
         ("preln_g1_ls0.25", f"{Q}/preln_ls0.25"), ("sandwich_g1_pa1.0", f"{Q}/src"),
         ("sandwich_g1_pa1.0", f"{G}/pa1.0"), ("sandwich_g1_pa0.25", f"{G}/pa0.25"))
for arm, ref in PAIRS:
    Mg, Mr = mod(f"{Q}/{arm}/model.py"), mod(f"{ref}/model.py")
    gate = Mg.CONFIG["attn_gate"]
    assert gate in ("g1", "const") and Mr.CONFIG.get("attn_gate", "none") == "none"
    assert Mg.CONFIG["depth_arch"] == Mr.CONFIG.get("depth_arch", "sandwich") and Mg.LS_ATTN == getattr(Mr, "LS_ATTN", 1.0)
    assert Mg.POST_ATTN_INIT == Mr.POST_ATTN_INIT
    for seed in (1, 2, 3):
        g, r = Mg.Qwen3(dict(Mg.CONFIG)), Mr.Qwen3(dict(Mr.CONFIG))
        g.init_weights(seed), r.init_weights(seed)
        sg, sr = g.state_dict(), r.state_dict()
        extra = [k for k in sg if k not in sr]
        want = [f"layers.{l}.attn_gate_{'w' if gate == 'g1' else 'theta'}" for l in range(6)]
        assert extra == want, extra
        assert [k for k in sg if k in sr] == list(sr), "order of the shared tensors differs"
        assert all(torch.equal(sg[k], sr[k]) for k in sr), "a shared tensor differs"
        if gate == "g1":
            ws = torch.stack([sg[k] for k in extra])
            assert ws.shape == (6, 512, 512)
            sd_g, sd_q = float(ws.std()), float(torch.stack([sg[f"layers.{l}.q_proj.weight"] for l in range(6)]).std())
            assert abs(sd_g / sd_q - 1) < 0.01 and float(ws.abs().max()) <= 3 / 512 ** 0.5 + 1e-7
            assert not any(torch.equal(sg[k], v) for k in extra for kk, v in sg.items() if kk != k and v.shape == sg[k].shape)
            info = f"W_g std {sd_g:.5f} vs q_proj {sd_q:.5f} (truncated N(0,1) at 3 SD: 0.9866 / sqrt(512) = {0.9866 / 512 ** 0.5:.5f})"
        else:
            assert all(bool((sg[k] == 0).all()) for k in extra)
            info = "theta all 0"
        print(f"{arm:20s} vs {os.path.relpath(ref, Q):18s} seed {seed}: {len(sr)} shared tensors equal, extra {len(extra)} "
              f"({extra[0]} ...); {info}", flush=True)
print("ALL OK")
