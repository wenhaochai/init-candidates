"""Test 2: preln_ls1.0 equals the arch ablation's pre-norm Qwen3 (nanosft/arch/decomp_qwen3/no_postnorm/model.py) in
function: copy no_postnorm's weights into the arm (LayerScale = 1, the arm's init), bf16 forward on the same tokens,
compare the logits. Also: at the same seed the two inits are equal (all shared tensors)."""
import os, sys, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _load import mod, batch  # noqa: E402
torch.set_num_threads(2)
R = mod("/scratch/gpfs/KARTHIKN/wc9403/project/nanotb/nanosft/arch/decomp_qwen3/no_postnorm/model.py")
A = mod(os.path.join(HERE, "..", "preln_ls1.0", "model.py"))
assert A.CONFIG["depth_arch"] == "preln" and A.LS_ATTN == 1.0 and A.LS_MLP == 1.0
for seed in (1, 2):
    cr, ca = dict(R.CONFIG, seq_len=512), dict(A.CONFIG, seq_len=512)
    r, a = R.Qwen3(cr), A.Qwen3(ca)
    r.init_weights(seed), a.init_weights(seed)
    sr, sa = r.state_dict(), a.state_dict()
    extra = sorted(set(sa) - set(sr))
    assert not (set(sr) - set(sa)) and all(".ls_" in k for k in extra)
    same_init = all(torch.equal(sr[k], sa[k]) for k in sr)
    # function test: random weights in r (incl. norm gains), copied into a
    g = torch.Generator().manual_seed(100 + seed)
    with torch.no_grad():
        for k, p in r.named_parameters():
            if p.ndim == 1:
                p.copy_(1 + 0.2 * torch.randn(p.shape, generator=g))
    a.load_state_dict({**r.state_dict(), **{k: sa[k] for k in extra}})
    assert all(bool((sa[k] == 1).all()) for k in extra)
    ids, flat, cos, sin, cu, mx = batch(A, ca, 2, 512, seed)
    with torch.no_grad():
        lr_ = R._M(r, None, "cpu", 512).logits(ids)
        la = A._M(a, None, "cpu", 512).logits(ids)
    d = (lr_ - la).abs().max().item()
    print(f"seed {seed}: same init {same_init}; LayerScale tensors {len(extra)} at 1; logits max |diff| {d:.3e} "
          f"(logit scale {lr_.abs().max().item():.2f}); bit-identical {torch.equal(lr_, la)}")
    assert same_init and d <= 1e-2
print("ALL OK")
