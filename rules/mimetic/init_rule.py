"""Mimetic initialization (Trockman and Kolter 2023, arXiv:2305.09828, eq. 1-2) on every attention layer, with the
paper's language-model constants (section 7): W_q W_k^T ~ alpha1 Z + beta1 I with alpha1 = 0, beta1 = 0.5, and
W_v W_o ~ alpha2 Z - beta2 I with alpha2 = beta2 = 0.2.

Transfer to this model (GQA, query head h reads key and value head g = h // (H / KV)):
- QK, alpha1 = 0: every query head h is set to the direction of its key head W_k[g], so q_h(x) . k_g(x) is a positive
  multiple of |W_k[g] x|^2 (the identity part on the key's row space). The paper's SVD factors a d x d target into two
  rank-k factors; with alpha1 = 0 the factors are equal up to scale, which is what this sets.
- VO, alpha2 = beta2: the output columns of head h become an equal mix of -W_v[g]^T and the reference draw (each part
  scaled to the same Frobenius norm), so W_o[:, h] W_v[g] = -beta P + alpha Z on the value's row space.
- Every matrix keeps its reference Frobenius norm, and each query head and each output block keeps its own norm: the
  trainer pins matrix norms, so only directions change. Keys and values are the reference draw.
No new random numbers: Z is the reference draw itself."""
import torch


def _unit(t):
    return t / torch.linalg.norm(t).clamp(min=1e-12)


@torch.no_grad()
def init_weights(model, cfg, seed):
    H, KV, hd = int(cfg["heads"]), int(cfg["kv_heads"]), int(cfg["head_dim"])
    rep = H // KV
    for blk in model.layers:
        wq, wk, wv, wo = blk.q_proj.weight, blk.k_proj.weight, blk.v_proj.weight, blk.o_proj.weight
        q, k, v, o = wq.double(), wk.double(), wv.double(), wo.double()
        nq, no = torch.linalg.norm(q), torch.linalg.norm(o)
        q_new, o_new = q.clone(), o.clone()
        for h in range(H):
            g = h // rep
            rq, rk = slice(h * hd, (h + 1) * hd), slice(g * hd, (g + 1) * hd)
            q_new[rq] = _unit(k[rk]) * torch.linalg.norm(q[rq])                    # alpha1 = 0, beta1 > 0
            ob = o[:, rq]
            mix = 0.2 * _unit(ob) - 0.2 * _unit(v[rk].T)                          # alpha2 Z - beta2 P
            o_new[:, rq] = _unit(mix) * torch.linalg.norm(ob)
        wq.copy_((q_new * (nq / torch.linalg.norm(q_new))).to(wq.dtype))
        wo.copy_((o_new * (no / torch.linalg.norm(o_new))).to(wo.dtype))
