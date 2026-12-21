"""12-19 host check: attnres_block arms now use attnres_blocks=4 (3 sublayers per block). Same seed, same init draws:
the attnres_block_ls1.0 logits must differ from attnres_ls1.0 (they were the same function with 8 blocks). Gradients of the block path are covered by
test5 and the JAX check at 2 sublayers per block."""
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _load import model_and_train, batch
torch.set_num_threads(2)
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = {}
for arm in ("attnres_ls1.0", "attnres_block_ls1.0"):
    M, T = model_and_train(os.path.join(H, arm)); c = dict(M.CONFIG, seq_len=512)
    assert c["attnres_blocks"] == (4 if "block" in arm else 8)
    m = M.Qwen3(c); m.init_weights(1)
    ids, *_ = batch(M, c, 2, 512, 1)
    lo = M._M(m, None, "cpu", 512).logits(ids)
    loss = torch.nn.functional.cross_entropy(lo[:, :-1].float().reshape(-1, lo.shape[-1]), ids[:, 1:].reshape(-1))
    out[arm] = lo.detach().float()
    print(arm, "blocks", c["attnres_blocks"], "loss", round(float(loss), 4), "finite", bool(torch.isfinite(lo).all()))
d = (out["attnres_ls1.0"] - out["attnres_block_ls1.0"]).abs().max().item()
print("logits max |diff| attnres vs attnres_block(4):", f"{d:.3e}")
print("OK" if d > 1e-3 else "FAIL: still the same function")
