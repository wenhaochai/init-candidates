"""Gate test 0: the attn_gate edit leaves every existing arm unchanged. For src/ and the 40 arms <arch>_ls<g>, the
model.py of this tree and the model.py of commit 37f4224 (the port, before the gate) give the same state dict (names,
order, values), bit-identical bf16 logits and bit-identical gradients of every parameter (6 layers, 130m widths, vocab
1024, 2 x 128 tokens, seed 3). The trainer change is two log fields (train.py: print and summary.json)."""
import os, subprocess, sys, tempfile, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _load import mod, batch  # noqa: E402
torch.set_num_threads(2)
Q = os.path.dirname(HERE)
REL = "docs/init/qwen3_resdesign"
OLD = "37f4224"
ARCHS = ("preln", "lns", "deepnorm", "keel", "hc", "mhc", "attnres", "attnres_block")
arms = ["src"] + [f"{a}_ls{g}" for a in ARCHS for g in (2.0, 1.0, 0.5, 0.25, 0.125)]


def run(M):
    c = dict(M.CONFIG, vocab=1024, seq_len=128)
    m = M.Qwen3(c); m.init_weights(3)
    ids, flat, cos, sin, cu, mx = batch(M, c, 2, 128, 3)
    lo = M._M(m, None, "cpu", 128).logits(ids)
    h = m.hidden(flat, cos, sin, cu, mx)
    (h.float() @ m.lm_head.weight.float().T).logsumexp(-1).mean().backward()
    return m.state_dict(), lo, {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}


with tempfile.TemporaryDirectory() as td:
    for arm in arms:
        old_src = subprocess.run(["git", "show", f"{OLD}:{REL}/{arm}/model.py"], cwd=Q, capture_output=True, text=True, check=True).stdout
        p = os.path.join(td, f"{arm}.py"); open(p, "w").write(old_src)
        Mo, Mn = mod(p), mod(os.path.join(Q, arm, "model.py"))
        assert Mn.CONFIG["attn_gate"] == "none" and "attn_gate" not in Mo.CONFIG
        so, lo, go = run(Mo)
        sn, ln, gn = run(Mn)
        assert list(so) == list(sn) and all(torch.equal(so[k], sn[k]) for k in so), arm
        assert torch.equal(lo, ln), arm
        assert list(go) == list(gn) and all(torch.equal(go[k], gn[k]) for k in go), arm
        print(f"{arm:22s} state dict {len(sn)} tensors, logits, {len(gn)} gradients bit-identical to {OLD}", flush=True)
print("ALL OK")
