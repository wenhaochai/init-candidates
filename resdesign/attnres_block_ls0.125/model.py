"""Qwen3 130M baseline architecture for the nanotb iso-parameter architecture comparison.

decomp_qwen3: nanosft/arch/qwen3/model.py plus two switches (CONFIG qk_norm, post_norm); with both True it is the base
model exactly (same parameters, initial values and hidden states).

Transcribed from baselines/qwen3_130m/model.py (port of Levanter Qwen3Config at 130M; see ARCH.md for official Qwen3
sources and every deviation):
  embed -> 6 x [x + post_attn_norm(attn(input_norm(x))); x + post_mlp_norm(mlp(post_attention_norm(x)))] -> norm -> lm_head
  hidden 512, MLP 1792 (SwiGLU), 8 heads = 8 KV heads, head_dim 64, RMSNorm eps 1e-5 with weight (also on q and k per head),
  RoPE theta 500000 (rotate-half, positions 0..T-1 inside each window), no biases, untied lm_head, vocab 128256.
  Attention is causal and restricted to the same document: a new document starts after every EOS (128001).
  Init: truncated normal (-3, 3) x 1/sqrt(fan_in) for Linear, x 1/hidden for the embedding; the embedding and lm_head
  share one draw scaled by 1/hidden and 1/sqrt(hidden).

Spec 8.2 interface: load(out_dir, device) -> M with tokenize / detokenize / token_offsets / bos_id / context / logits.

qwen3_resdesign: CONFIG depth_arch picks how the two sublayers of every layer meet the residual stream, ported from the
owner's JAX reference marin-pls/experiments/references/depth_arch_qwen3.py (DepthBench designs; default variant flags,
dynamic routing). F is a sublayer's branch output (attention after o_proj, MLP after down_proj), RN an RMSNorm with a
learned scale, l the 0-based layer, k = 2 l + j the sublayer (j = 0 attention, 1 MLP), L layers, m = 4 streams:
    sandwich       x + RN_out(F(RN_in(x)))  the base, unchanged (no LayerScale: its post-norm gains are the knob)
    preln          h <- h + lam F(RN(h))
    lns            h <- h + lam F(RN(h) bf16(1/sqrt(l+1)))
    deepnorm       h <- LN(a h + lam F(h)), a = (2L)^(1/4), LN mean-centring with a scale, no bias; v, o, gate, up,
                   down scaled by (8L)^(-1/4) at init; no pre-norm
    keel           h <- RN_post(2L h + lam F(RN_pre(h))); layer 0: attention h + lam F(RN_pre(h)), MLP RN_post(h + lam F)
    hc             H <- H A + w (x) (lam F(RN(x))), x = sum_s r_s H_s, r / A / w static + s tanh(RMS(H_s) W) (dynamic HC)
    mhc            the same update with r = sigmoid, w = 2 sigmoid, A = Sinkhorn of one projection of RMS(concat H)
    attnres        every sublayer reads sum_i softmax_i(q . (g * RMS(v_i))) v_i over v_0 = embedding, v_i = lam F_i
    attnres_block  the same over finished blocks' sums (per_block = max(1, 2L // attnres_blocks) sublayers per block)
lam is a learned per-channel LayerScale (ls_attn starts at LS_ATTN, ls_mlp at LS_MLP), applied to F where F meets the
state. hc / mhc read out the sum of the streams; attnres* read out the head's mix. See PORT_REPORT.md.

qwen3_resdesign gate (GATE_REPORT.md): CONFIG attn_gate multiplies the SDPA output o [N, H*hd] elementwise before o_proj,
in f32, cast back (Inkling's _attn_out_and_sconv):
    none   no gate (default; every other tensor and op unchanged)
    g1     o * sigmoid(X W_g^T), X = the pre-normed attention input (the tensor q_proj reads), W_g (H*hd, D) drawn as
           q_proj after every other draw, trained by MuonH (Qiu et al. 2025, arXiv 2505.06708, position G1)
    const  o * sigmoid(theta), theta (H*hd,) starts at 0 (gate 0.5), trained by the 1-D Adam group
"""
import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

BOS_ID, EOS_ID = 128000, 128001
CONFIG = dict(
    vocab=128256,
    hidden=512,
    inter=1792,
    layers=6,
    heads=8,
    kv_heads=8,
    head_dim=64,
    rope_theta=500000.0,
    eps=1e-5,
    seq_len=32768,
    # decomp_qwen3 switches (the values here are nanosft/arch/qwen3; each leave-one-out run flips one)
    qk_norm=True,      # False: no per-head RMSNorm on q and k (q_norm, k_norm removed), as Llama 3
    post_norm=True,    # False: no RMSNorm on the attention and MLP outputs (pre-norm only), as Llama 3
    # qwen3_resdesign: residual design (ARCHS); post_norm applies to "sandwich" only
    depth_arch="attnres_block",   # qwen3_resdesign arm attnres_block_ls0.125
    hc_streams=4,       # hc, mhc: residual streams
    attnres_blocks=4,   # attnres_block: blocks (sublayers per block = max(1, 2 * layers // attnres_blocks))
    attn_gate="none",   # qwen3_resdesign gate: "none", "g1" (sigmoid(X W_g) per head and channel), "const" (sigmoid(theta))
)
GATES = ("none", "g1", "const")
ARCHS = ("sandwich", "preln", "lns", "deepnorm", "keel", "hc", "mhc", "attnres", "attnres_block")
LS_ATTN = 0.125   # qwen3_resdesign: start of the attention LayerScale (arms differ from src/ only in lines make_arms.py sets)
LS_MLP = 1.0    # qwen3_resdesign: start of the MLP LayerScale (fixed)
NEW_PARAMS = ("hyper", "query", "key_gain")   # name fragments of the routing parameters a design adds (own Adam, eps 1e-8)
MHC_READ_BIAS, MHC_RES_OFF_DIAGONAL = 8.0, -8.0   # DepthBench's "0/-8 gap-8" init
DT = torch.bfloat16   # compute dtype (checks set torch.float32 for the f32 cross-check against the JAX code)
_TAP = None   # checks: _TAP(layer, j, F, lam_F) sees every branch output and the value that meets the state
_GTAP = None  # checks: _GTAP(layer, o, o_gated) sees the SDPA output before and after the gate (o_proj reads o_gated)


def is_new_param(name):
    return any(f in name for f in NEW_PARAMS)

_FA3 = None


def fa3():
    global _FA3
    if _FA3 is None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from kernels import get_kernel
        _FA3 = get_kernel("kernels-community/flash-attn3", version=1)
    return _FA3


def rms_norm(x, w, eps):
    # Normalized and weighted in f32, then cast to the input dtype (prevents NaNs in compiled bf16 norm-weight grads).
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w, eps=eps).to(x.dtype)


def rope_tables(T, head_dim, theta, device):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    freqs = torch.outer(torch.arange(T, device=device, dtype=torch.float32), inv_freq)
    emb = torch.cat([freqs, freqs], -1)
    return emb.cos(), emb.sin()   # [T, head_dim] f32


def apply_rope(x, cos, sin):
    # x [N, H, D] (N tokens), cos/sin [N, D]
    d = x.shape[-1] // 2
    xf = x.float()
    rot = torch.cat([-xf[..., d:], xf[..., :d]], -1)
    return (xf * cos[:, None] + rot * sin[:, None]).to(x.dtype)


def _cpu_varlen_causal_attn(q, k, v, cu_seqlens, enable_gqa):
    """# nanotb: exact f32-accumulated varlen causal attention fallback for CPU checks and CPU scoring."""
    outs = []
    idx64 = torch.arange(64, device=q.device)
    for i in range(cu_seqlens.numel() - 1):
        a, b = int(cu_seqlens[i]), int(cu_seqlens[i + 1])
        L = b - a
        if L <= 0:
            continue
        pad = (-L) % 64
        Lp = L + pad
        qs = F.pad(q[a:b].transpose(0, 1).unsqueeze(0).float(), (0, 0, 0, pad))
        ks = F.pad(k[a:b].transpose(0, 1).unsqueeze(0).float(), (0, 0, 0, pad))
        vs = F.pad(v[a:b].transpose(0, 1).unsqueeze(0).float(), (0, 0, 0, pad))
        tiles = []
        for t0 in range(0, Lp, 64):
            t1 = t0 + 64
            mask = (t0 + idx64)[:, None] >= torch.arange(t1, device=q.device)[None, :]
            ot = F.scaled_dot_product_attention(qs[:, :, t0:t1], ks[:, :, :t1], vs[:, :, :t1],
                                                attn_mask=mask, enable_gqa=enable_gqa)
            tiles.append(ot)
        os_ = torch.cat(tiles, dim=2)
        outs.append(os_[0, :, :L, :].transpose(0, 1).to(q.dtype))
    return torch.cat(outs, dim=0) if outs else q.new_empty((0, q.shape[1], v.shape[2]))


POST_ATTN_INIT = 1.0   # qwen3_gain: start of the sandwich's post_attn_layernorm gain (set by make_arms.py)

class HyperParams(nn.Module):
    """hc: one sublayer's hyper-connection weights (static offsets from the init constants, dynamic projections)."""

    def __init__(self, D, m):
        super().__init__()
        self.read = nn.Parameter(torch.zeros(m))          # (stream,)
        self.res = nn.Parameter(torch.zeros(m, m))        # (stream, stream_out)
        self.write = nn.Parameter(torch.zeros(m))         # (stream_out,)
        self.w_read = nn.Parameter(torch.zeros(D))
        self.w_res = nn.Parameter(torch.zeros(D, m))      # (embed, stream_out)
        self.w_write = nn.Parameter(torch.zeros(D))
        self.scale = nn.Parameter(torch.full((2,), 0.01))  # dynamic scales of read / mixing and of write


class MhcParams(nn.Module):
    """mhc: one sublayer's routing: phi (stream, embed, m + m + m^2: read, write, residual (out, in) row-major), the
    logits' bias offsets from the init constants, and the three gains."""

    def __init__(self, D, m):
        super().__init__()
        self.phi = nn.Parameter(torch.zeros(m, D, m * m + 2 * m))
        self.bias = nn.Parameter(torch.zeros(m * m + 2 * m))
        self.gain = nn.Parameter(torch.full((3,), 0.01))


class Block(nn.Module):
    def __init__(self, c, layer=0):
        super().__init__()
        arch = self.arch = c.get("depth_arch", "sandwich")
        assert arch in ARCHS, arch
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        self.H, self.KV, self.hd, self.eps = H, KV, hd, c["eps"]
        self.q_proj = nn.Linear(D, H * hd, bias=False)
        self.k_proj = nn.Linear(D, KV * hd, bias=False)
        self.v_proj = nn.Linear(D, KV * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)
        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)
        if arch != "deepnorm":   # qwen3_resdesign: deepnorm has no pre-norm (JAX keeps an unused ln_1 / ln_2)
            self.input_layernorm = nn.Parameter(torch.ones(D))
        # decomp_qwen3: post_norm=False drops post_attn_layernorm and post_mlp_layernorm, qk_norm=False drops q_norm
        # and k_norm (registration order of the kept tensors unchanged)
        self.post_norm, self.qk_norm = c.get("post_norm", True) and arch == "sandwich", c.get("qk_norm", True)
        if self.post_norm:
            self.post_attn_layernorm = nn.Parameter(torch.ones(D))
        if arch != "deepnorm":
            self.post_attention_layernorm = nn.Parameter(torch.ones(D))
        if self.post_norm:
            self.post_mlp_layernorm = nn.Parameter(torch.ones(D))
        if self.qk_norm:
            self.q_norm = nn.Parameter(torch.ones(hd))
            self.k_norm = nn.Parameter(torch.ones(hd))
        if arch != "sandwich":   # qwen3_resdesign: LayerScale on both branches, and the design's own parameters
            self.ls_attn = nn.Parameter(torch.ones(D))
            self.ls_mlp = nn.Parameter(torch.ones(D))
            if arch == "deepnorm" or (arch == "keel" and layer > 0):   # keel's layer 0 attention has no post norm
                self.post_1 = nn.Parameter(torch.ones(D))
            if arch in ("deepnorm", "keel"):
                self.post_2 = nn.Parameter(torch.ones(D))
            m = c.get("hc_streams", 4)
            if arch == "hc":
                self.hyper = nn.ModuleList([HyperParams(D, m) for _ in range(2)])
            if arch == "mhc":
                self.hyper = nn.ModuleList([MhcParams(D, m) for _ in range(2)])
            if arch.startswith("attnres"):
                self.query = nn.Parameter(torch.zeros(2, D))      # (sub, embed) pseudo-queries, init 0
                self.key_gain = nn.Parameter(torch.ones(2, D))    # (sub, embed) key gains, init 1
        # qwen3_resdesign gate: registered last, so every other tensor keeps its name and order (zeros: no RNG draw here)
        self.layer, self.attn_gate = layer, c.get("attn_gate", "none")
        assert self.attn_gate in GATES, self.attn_gate
        if self.attn_gate == "g1":
            self.attn_gate_w = nn.Parameter(torch.zeros(H * hd, D))   # 2-D block matrix: MuonH, like q_proj
        elif self.attn_gate == "const":
            self.attn_gate_theta = nn.Parameter(torch.zeros(H * hd))  # 1-D: the Adam group of the norms and LayerScales

    def forward(self, x, cos, sin, cu_seqlens, max_seqlen):
        # x [N, D] bf16 (all windows of this rank flattened); cu_seqlens [S+1] int32 document boundaries
        qn, kn = (self.q_norm, self.k_norm) if self.qk_norm else (None, None)
        ln_pa, ln_pm = (self.post_attn_layernorm, self.post_mlp_layernorm) if self.post_norm else (None, None)
        q, k, v = _PRE(x, self.input_layernorm, self.q_proj.weight, self.k_proj.weight, self.v_proj.weight,
                       qn, kn, cos, sin, self.H, self.KV, self.hd, self.eps)
        if x.is_cuda:
            o = fa3().flash_attn_varlen_func(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, causal=True)
            if isinstance(o, tuple):
                o = o[0]
        else:
            o = _cpu_varlen_causal_attn(q, k, v, cu_seqlens, enable_gqa=(self.H != self.KV))
        o = gate_attn(self, o, x, self.input_layernorm, None)   # qwen3_resdesign gate (none: o unchanged)
        return _POST(x, o, self.o_proj.weight, ln_pa, self.post_attention_layernorm,
                     self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight, ln_pm, self.eps)


def block_pre(x, ln, wq, wk, wv, qn, kn, cos, sin, H: int, KV: int, hd: int, eps: float):
    N = x.shape[0]
    h = rms_norm(x, ln, eps).to(DT)
    q = F.linear(h, wq.to(DT)).view(N, H, hd)
    k = F.linear(h, wk.to(DT)).view(N, KV, hd)
    v = F.linear(h, wv.to(DT)).view(N, KV, hd)
    if qn is not None:   # decomp_qwen3 qk_norm
        q, k = rms_norm(q, qn, eps), rms_norm(k, kn, eps)
    q = apply_rope(q, cos, sin)
    k = apply_rope(k, cos, sin)
    return q, k, v


def block_post(x, o, wo, ln_pa, ln_pre_mlp, wg, wu, wd, ln_pm, eps: float):
    N = x.shape[0]
    a = F.linear(o.reshape(N, -1), wo.to(DT))
    x = x + (rms_norm(a, ln_pa, eps) if ln_pa is not None else a)   # decomp_qwen3 post_norm
    h = rms_norm(x, ln_pre_mlp, eps)
    m = F.linear(F.silu(F.linear(h, wg.to(DT))) * F.linear(h, wu.to(DT)), wd.to(DT))
    return x + (rms_norm(m, ln_pm, eps) if ln_pm is not None else m)


_PRE, _POST = block_pre, block_post


def gate_g1(o, x, ln, sc, wg, eps: float):
    """G1 gate on the SDPA output o [N, H, hd]: X = the attention input as q_proj reads it (pre-norm ln, lns factor sc,
    cast to DT; the same ops as block_pre / sub_qkv), gate = sigmoid(X W_g^T) in f32, (o * gate) cast back. [N, H*hd]"""
    h = rms_norm(x, ln, eps) if ln is not None else x
    if sc is not None:
        h = h * sc
    h = h.to(DT)
    gate = torch.sigmoid(F.linear(h, wg.to(DT)).float())
    return (o.reshape(o.shape[0], -1).float() * gate).to(o.dtype)


def gate_const(o, theta):
    """Input-independent gate: o * sigmoid(theta) per head and channel, in f32, cast back. [N, H*hd]"""
    return (o.reshape(o.shape[0], -1).float() * torch.sigmoid(theta.float())).to(o.dtype)


_G1, _GC = gate_g1, gate_const


def gate_attn(blk, o, x, ln, sc):
    """Block blk's gate (CONFIG attn_gate) on its SDPA output o; x, ln, sc as the attention's q projection reads them."""
    if blk.attn_gate == "none":
        return o
    og = _G1(o, x, ln, sc, blk.attn_gate_w, blk.eps) if blk.attn_gate == "g1" else _GC(o, blk.attn_gate_theta)
    if _GTAP is not None:
        _GTAP(blk.layer, o, og)
    return og


def compile_blocks(**kw):
    """torch.compile the dense parts of a block (attention stays eager: its cu_seqlens length varies per batch)."""
    global _PRE, _POST, _G1, _GC
    _PRE, _POST = torch.compile(block_pre, **kw), torch.compile(block_post, **kw)
    _G1, _GC = torch.compile(gate_g1, **kw), torch.compile(gate_const, **kw)   # qwen3_resdesign gate
    compile_designs(**kw)   # qwen3_resdesign (no effect on sandwich, which uses _PRE / _POST only)


# ------------------------------------------------------------------------------------- qwen3_resdesign: the designs
def attend(q, k, v, cu_seqlens, max_seqlen, H, KV):
    """Block.forward's attention call (FA3 varlen on GPU, the exact f32 fallback on CPU)."""
    if q.is_cuda:
        o = fa3().flash_attn_varlen_func(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, causal=True)
        return o[0] if isinstance(o, tuple) else o
    return _cpu_varlen_causal_attn(q, k, v, cu_seqlens, enable_gqa=(H != KV))


def sub_qkv(x, ln, sc, wq, wk, wv, qn, kn, cos, sin, H: int, KV: int, hd: int, eps: float):
    """block_pre with an optional pre-norm (ln None: deepnorm) and lns's factor sc (a 0-d tensor in DT, or None)."""
    N = x.shape[0]
    h = rms_norm(x, ln, eps) if ln is not None else x
    if sc is not None:
        h = h * sc
    h = h.to(DT)
    q = F.linear(h, wq.to(DT)).view(N, H, hd)
    k = F.linear(h, wk.to(DT)).view(N, KV, hd)
    v = F.linear(h, wv.to(DT)).view(N, KV, hd)
    if qn is not None:
        q, k = rms_norm(q, qn, eps), rms_norm(k, kn, eps)
    return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v


def sub_attn_out(o, wo):
    return F.linear(o.reshape(o.shape[0], -1), wo.to(DT))


def sub_mlp(x, ln, sc, wg, wu, wd, eps: float):
    h = rms_norm(x, ln, eps) if ln is not None else x
    if sc is not None:
        h = h * sc
    h = h.to(DT)
    return F.linear(F.silu(F.linear(h, wg.to(DT))) * F.linear(h, wu.to(DT)), wd.to(DT))


def layer_scale(f, lam):
    """lam * F: per-channel LayerScale in f32, cast back to the branch's dtype."""
    return (f.float() * lam).to(f.dtype)


def comb_add(h, g):              # preln, lns, keel's layer-0 attention: h + lam F
    return h + g


def comb_deepnorm(h, g, w, a: float, eps: float):   # LN(a h + lam F), mean-centring LayerNorm with a scale, no bias
    return F.layer_norm(h.float() * a + g.float(), (h.shape[-1],), weight=w, bias=None, eps=eps).to(h.dtype)


def comb_keel(h, g, w, a: float, eps: float):       # RN_post(a h + lam F)
    return F.rms_norm(h.float() * a + g.float(), (h.shape[-1],), weight=w, eps=eps).to(h.dtype)


def rms_free(x, eps: float = 1e-6):
    """JAX _rms: parameter-free RMS normalisation over the last axis in f32, returned in x's dtype."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def hc_route(H, read_off, res_off, write_off, w_read, w_res, w_write, scale, c_read):
    """Dynamic HC routing of one sublayer on the streams H [N, m, D]. Returns the branch input x [N, D] (= sum_s r_s
    H_s, a dot in the compute dtype as in JAX), the mixing res [N, s, o] and the write [N, o], both f32."""
    m = H.shape[1]
    Hn = rms_free(H).float()
    s_rr, s_w = scale[0], scale[1]
    read = c_read + read_off + s_rr * torch.tanh(Hn @ w_read)                                         # [N, s]
    res = torch.eye(m, device=H.device) + res_off + s_rr * torch.tanh(Hn @ w_res)                      # [N, s, o]
    write = 1.0 + write_off + s_w * torch.tanh(Hn @ w_write)                                          # [N, o] (stream o's own H_o)
    x = torch.einsum("ns,nsd->nd", read.to(H.dtype), H)
    return x, res, write


def hc_update(H, res, write, g):
    """H_o <- sum_s A[s, o] H_s + w_o (lam F), in the compute dtype (JAX: dot(res.astype(H.dtype), H) + upd)."""
    return torch.einsum("nso,nsd->nod", res.to(H.dtype), H) + write.to(H.dtype)[:, :, None] * g[:, None, :]


def sinkhorn_liger(lg, iters: int = 20, eps: float = 1e-6):
    """Liger Kernel 0.8.0's mHC Sinkhorn on logits [..., out, in] in f32: softmax over the inputs, column normalisation,
    then iters - 1 rounds of row and column normalisation."""
    lg = lg.float()
    mat = torch.exp(lg - lg.amax(-1, keepdim=True))
    mat = mat / mat.sum(-1, keepdim=True) + eps
    mat = mat / (mat.sum(-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        mat = mat / (mat.sum(-1, keepdim=True) + eps)
        mat = mat / (mat.sum(-2, keepdim=True) + eps)
    return mat


def mhc_route(H, phi, bias, gain, const):
    """mHC routing of one sublayer on H [N, m, D]: x = sum_i r_i H_i (f32, cast to DT), A [N, out, in], write [N, out]."""
    N, m, D = H.shape
    Hf = H.float()
    inv = torch.rsqrt(Hf.pow(2).mean((1, 2)) + 1e-6)                                     # RMS over the concatenated streams
    mix = (H.reshape(N, m * D).float() @ phi.reshape(m * D, -1).to(H.dtype).float()) * inv[:, None]   # bf16 x bf16 -> f32
    c = const + bias
    pre = mix[:, :m] * gain[0] + c[:m]
    post = mix[:, m:2 * m] * gain[1] + c[m:2 * m]
    res = mix[:, 2 * m:] * gain[2] + c[2 * m:]
    read, write = torch.sigmoid(pre), 2.0 * torch.sigmoid(post)
    x = (read[:, :, None] * Hf).sum(1).to(H.dtype)
    A = sinkhorn_liger(res.view(N, m, m))
    return x, A, write


def mhc_update(H, A, write, g):
    """H_o <- sum_i A[o, i] H_i + w_o (lam F), in f32, stored in the compute dtype."""
    return (torch.einsum("noi,nid->nod", A, H.float()) + write[:, :, None] * g.float()[:, None, :]).to(H.dtype)


def rinv(v):
    """attnres: 1 / RMS(v) per token, f32 (JAX _put)."""
    vf = v.float()
    return torch.rsqrt(vf.pow(2).mean(-1) + 1e-6)


def mix_full(q, vs, rs):
    """attnres (JAX _mix_buf): logits_i = (v_i . bf16(q)) / RMS(v_i) accumulated in f32, softmax in f32, and
    sum_i bf16(w_i) v_i accumulated in f32, returned in the compute dtype."""
    qb = q.to(vs[0].dtype).float()
    logits = torch.stack([(v.float() @ qb) * r for v, r in zip(vs, rs)])          # [n, N]
    w = torch.softmax(logits, 0).to(vs[0].dtype).float()
    out = w[0][:, None] * vs[0].float()
    for i in range(1, len(vs)):
        out = out + w[i][:, None] * vs[i].float()
    return out.to(vs[0].dtype)


def mix_loop(q, vs, ks):
    """attnres_block (JAX _mix, the Python loop): logits_i = RMS-normalised key k_i (compute dtype) . q in f32, softmax
    in f32, and v_0 bf16(w_0) + v_1 bf16(w_1) + ... in the compute dtype."""
    qf = q.float()
    w = torch.softmax(torch.stack([k.float() @ qf for k in ks]), 0)
    out = vs[0] * w[0].to(vs[0].dtype)[:, None]
    for i in range(1, len(vs)):
        out = out + vs[i] * w[i].to(vs[i].dtype)[:, None]
    return out


_QKV, _AO, _MLP, _LS, _ADD, _DEEP, _KEEL = sub_qkv, sub_attn_out, sub_mlp, layer_scale, comb_add, comb_deepnorm, comb_keel
_HCR, _HCU, _MHCR, _MHCU, _RINV, _RMSF, _MIXF, _MIXL = (hc_route, hc_update, mhc_route, mhc_update, rinv, rms_free,
                                                         mix_full, mix_loop)


def compile_designs(**kw):
    global _QKV, _AO, _MLP, _LS, _ADD, _DEEP, _KEEL, _HCR, _HCU, _MHCR, _MHCU, _RINV, _RMSF, _MIXF, _MIXL
    import torch._dynamo
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)   # mix: one graph per source count
    _QKV, _AO, _MLP, _LS, _ADD, _DEEP, _KEEL = (torch.compile(f, **kw) for f in (
        sub_qkv, sub_attn_out, sub_mlp, layer_scale, comb_add, comb_deepnorm, comb_keel))
    _HCR, _HCU, _MHCR, _MHCU, _RINV, _RMSF, _MIXF, _MIXL = (torch.compile(f, **kw) for f in (
        hc_route, hc_update, mhc_route, mhc_update, rinv, rms_free, mix_full, mix_loop))


class Qwen3(nn.Module):
    def __init__(self, c=CONFIG):
        super().__init__()
        self.c = dict(c)
        self.embed = nn.Embedding(c["vocab"], c["hidden"])
        self.layers = nn.ModuleList([Block(c, i) for i in range(c["layers"])])
        self.norm = nn.Parameter(torch.ones(c["hidden"]))
        self.lm_head = nn.Linear(c["hidden"], c["vocab"], bias=False)
        self.arch = c.get("depth_arch", "sandwich")
        if self.arch.startswith("attnres"):   # qwen3_resdesign: the head's mix
            self.final_query = nn.Parameter(torch.zeros(c["hidden"]))
            self.final_key_gain = nn.Parameter(torch.ones(c["hidden"]))

    @torch.no_grad()
    def init_weights(self, seed):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(seed)

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = self.c["hidden"]
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)                       # EmbeddingStandardParam: 1 / Embed
        self.lm_head.weight.copy_(z / math.sqrt(D))          # same key as the embedding in Levanter
        for blk in self.layers:
            for lin in (blk.q_proj, blk.k_proj, blk.v_proj, blk.o_proj, blk.gate_proj, blk.up_proj, blk.down_proj):
                lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
        for blk in self.layers:      # qwen3_resdesign gate g1: W_g drawn as q_proj, after every other draw
            if blk.attn_gate == "g1":
                blk.attn_gate_w.copy_(tn(blk.attn_gate_w.shape) / math.sqrt(blk.attn_gate_w.shape[1]))
        for n, p in self.named_parameters():
            if p.ndim == 1:
                p.fill_(1.0)
        for blk in self.layers:      # qwen3_gain: start value of the attention-output norm gain (base 1.0)
            if blk.post_norm:
                blk.post_attn_layernorm.fill_(POST_ATTN_INIT)
        if self.arch != "sandwich":
            self._init_design()
        for blk in self.layers:      # qwen3_resdesign gate const: theta 0, gate sigmoid(0) = 0.5 (the 1-D fill set it to 1)
            if blk.attn_gate == "const":
                blk.attn_gate_theta.zero_()

    @torch.no_grad()
    def _init_design(self):
        """qwen3_resdesign: the design's init (depth_arch_qwen3.py DepthArchLayer.init / DepthArchTransformer.init) on top
        of the base draws, and the LayerScale starts."""
        arch, L, m = self.arch, self.c["layers"], self.c.get("hc_streams", 4)
        for blk in self.layers:
            if arch == "deepnorm":   # v, o and the three MLP weights x (8L)^(-1/4)
                b = (8 * L) ** -0.25
                for lin in (blk.v_proj, blk.o_proj, blk.gate_proj, blk.up_proj, blk.down_proj):
                    lin.weight.mul_(b)
            if arch in ("hc", "mhc"):   # attention output and MLP down projections x 1/sqrt(m)
                for lin in (blk.o_proj, blk.down_proj):
                    lin.weight.mul_(1.0 / math.sqrt(m))
            if arch == "hc":
                for p in blk.hyper:
                    for t in (p.read, p.res, p.write, p.w_read, p.w_res, p.w_write):
                        t.zero_()
                    p.scale.fill_(0.01)
            if arch == "mhc":
                for p in blk.hyper:
                    p.phi.zero_(), p.bias.zero_(), p.gain.fill_(0.01)
            if arch.startswith("attnres"):
                blk.query.zero_(), blk.key_gain.fill_(1.0)
            blk.ls_attn.fill_(LS_ATTN)
            blk.ls_mlp.fill_(LS_MLP)
        if arch.startswith("attnres"):
            self.final_query.zero_(), self.final_key_gain.fill_(1.0)

    def _consts(self, device):
        """Per-sublayer constants as tensors (no recompilation per layer): lns's factor bf16(1/sqrt(l+1)) per layer, hc's
        read one-hot e_{k mod m}, mhc's bias constants (read +8 on stream k mod m, -8 elsewhere; write 0; residual 0 on
        the diagonal, -8 off it, row-major (out, in))."""
        key = (str(device), DT)
        cache = self.__dict__.setdefault("_const_cache", {})
        if key not in cache:
            L, m = self.c["layers"], self.c.get("hc_streams", 4)
            lns = [torch.rsqrt(torch.tensor(l + 1.0, dtype=torch.float32)).to(DT).to(device) for l in range(L)]
            hot = [(torch.arange(m) == k % m).float().to(device) for k in range(2 * L)]
            res = (MHC_RES_OFF_DIAGONAL * (1.0 - torch.eye(m))).reshape(-1)
            mhc = [torch.cat([MHC_READ_BIAS * (2.0 * (torch.arange(m) == k % m).float() - 1.0), torch.zeros(m), res]).to(device)
                   for k in range(2 * L)]
            cache[key] = dict(lns=lns, hot=hot, mhc=mhc)
        return cache[key]

    def hidden(self, ids, cos, sin, cu_seqlens, max_seqlen):
        """ids [N] (windows flattened) -> final-normed hidden states [N, D] in bf16."""
        x = self.embed(ids).to(DT)
        if self.arch != "sandwich":
            return rms_norm(self._design_state(x, cos, sin, cu_seqlens, max_seqlen), self.norm, self.c["eps"])
        for blk in self.layers:
            x = blk(x, cos, sin, cu_seqlens, max_seqlen)
        return rms_norm(x, self.norm, self.c["eps"])

    # -------------------------------------------------------------------------- qwen3_resdesign: the design loops
    def _branch(self, blk, j, x, sc, cos, sin, cu_seqlens, max_seqlen):
        """Sublayer j's branch F on its input x, including the pre-norm where the design has one (deepnorm: none)."""
        eps = self.c["eps"]
        if j == 0:
            qn, kn = (blk.q_norm, blk.k_norm) if blk.qk_norm else (None, None)
            q, k, v = _QKV(x, getattr(blk, "input_layernorm", None), sc, blk.q_proj.weight, blk.k_proj.weight,
                           blk.v_proj.weight, qn, kn, cos, sin, blk.H, blk.KV, blk.hd, eps)
            o = gate_attn(blk, attend(q, k, v, cu_seqlens, max_seqlen, blk.H, blk.KV), x,
                          getattr(blk, "input_layernorm", None), sc)   # qwen3_resdesign gate (none: o unchanged)
            return _AO(o, blk.o_proj.weight)
        return _MLP(x, getattr(blk, "post_attention_layernorm", None), sc, blk.gate_proj.weight, blk.up_proj.weight,
                    blk.down_proj.weight, eps)

    def _scaled(self, blk, l, j, f):
        """lam * F, the value that meets the state (the hook point of checks/ls_check.py)."""
        g = _LS(f, blk.ls_attn if j == 0 else blk.ls_mlp)
        if _TAP is not None:
            _TAP(l, j, f, g)
        return g

    def _design_state(self, x, cos, sin, cu, mx):
        """The state the final norm reads: h (preln ... keel), the sum of the streams (hc, mhc), the head's mix (attnres*)."""
        arch, L, eps = self.arch, self.c["layers"], self.c["eps"]
        K = self._consts(x.device)
        if arch in ("preln", "lns", "deepnorm", "keel"):
            h = x
            for l, blk in enumerate(self.layers):
                sc = K["lns"][l] if arch == "lns" else None
                for j in range(2):
                    g = self._scaled(blk, l, j, self._branch(blk, j, h, sc, cos, sin, cu, mx))
                    if arch == "deepnorm":
                        h = _DEEP(h, g, blk.post_1 if j == 0 else blk.post_2, (2 * L) ** 0.25, eps)
                    elif arch == "keel" and l == 0 and j == 0:   # the first layer's attention: a plain Pre-LN update
                        h = _ADD(h, g)
                    elif arch == "keel":                          # the first layer's MLP drops the gain 2L
                        h = _KEEL(h, g, blk.post_1 if j == 0 else blk.post_2, 1.0 if l == 0 else float(2 * L), eps)
                    else:
                        h = _ADD(h, g)
            return h
        if arch in ("hc", "mhc"):
            m = self.c.get("hc_streams", 4)
            H = x[:, None, :].expand(x.shape[0], m, x.shape[1]).contiguous()   # the embedding copied to every stream
            for l, blk in enumerate(self.layers):
                for j in range(2):
                    p, k = blk.hyper[j], 2 * l + j
                    if arch == "hc":
                        xin, A, w = _HCR(H, p.read, p.res, p.write, p.w_read, p.w_res, p.w_write, p.scale, K["hot"][k])
                    else:
                        xin, A, w = _MHCR(H, p.phi, p.bias, p.gain, K["mhc"][k])
                    g = self._scaled(blk, l, j, self._branch(blk, j, xin, None, cos, sin, cu, mx))
                    H = _HCU(H, A, w, g) if arch == "hc" else _MHCU(H, A, w, g)
            return H.sum(1)   # the readout: the sum of the streams (compute dtype, as hax.sum)
        # attnres (full: the two-level scan's numerics) and attnres_block (the Python loop's numerics)
        blocks = arch == "attnres_block"
        qe = [(blk.query.float() * blk.key_gain.float()) for blk in self.layers]   # (sub, embed) q * g per layer
        q_final = self.final_query.float() * self.final_key_gain.float()
        if not blocks:
            vs, rs = [x], [_RINV(x)]
            h = x   # layer 0's attention reads the one source, the embedding
            for l, blk in enumerate(self.layers):
                for j in range(2):
                    g = self._scaled(blk, l, j, self._branch(blk, j, h, None, cos, sin, cu, mx))
                    vs.append(g), rs.append(_RINV(g))
                    q = qe[l][1] if j == 0 else (qe[l + 1][0] if l + 1 < L else q_final)
                    h = _MIXF(q, vs, rs)   # j = 0: this layer's MLP input; j = 1: the next attention's (or the head's)
            return h
        per_block = max(1, (2 * L) // self.c.get("attnres_blocks", 8))
        vals, keys, partial, n_in = [x], [_RMSF(x)], None, 0

        def sources():
            if partial is not None:
                return vals + [partial], keys + [_RMSF(partial)]
            return vals, keys

        for l, blk in enumerate(self.layers):
            for j in range(2):
                sv, sk = sources()
                g = self._scaled(blk, l, j, self._branch(blk, j, _MIXL(qe[l][j], sv, sk), None, cos, sin, cu, mx))
                partial = g if partial is None else partial + g
                n_in += 1
                if n_in == per_block:
                    vals, keys, partial, n_in = vals + [partial], keys + [_RMSF(partial)], None, 0
        sv, sk = sources()
        return _MIXL(q_final, sv, sk)


def param_counts(model):
    """Return total, embedding, lm_head, non_embedding, and active_non_embedding parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    emb = model.embed.weight.numel()
    head = model.lm_head.weight.numel()
    non_emb = total - emb - head
    return {
        "total_params": total,
        "embed_params": emb,
        "lm_head_params": head,
        "embedding_plus_head_params": emb + head,
        "non_embedding_params": non_emb,
        "active_non_embedding_params": non_emb,
    }


def doc_boundaries(ids_2d):
    """ids [B, T] (CPU or GPU) -> cu_seqlens int32 over the flattened B*T tokens: a document starts at every window
    start and after every EOS (Levanter: segment id = cumsum(token[t-1] == EOS))."""
    B, T = ids_2d.shape
    starts = torch.zeros(B, T, dtype=torch.bool, device=ids_2d.device)
    starts[:, 0] = True
    starts[:, 1:] = ids_2d[:, :-1] == EOS_ID
    pos = torch.nonzero(starts.flatten()).flatten().to(torch.int32)
    cu = torch.cat([pos, torch.tensor([B * T], dtype=torch.int32, device=ids_2d.device)])
    max_len = int((cu[1:] - cu[:-1]).max())
    return cu, max_len


class _M:
    """Spec 8.2 model object."""

    def __init__(self, model, tok, device, context):
        self.model, self.tok, self.device = model, tok, device
        self.bos_id = None   # training windows start anywhere in a session, without an added BOS
        self.context = context
        self._rope = rope_tables(context, model.c["head_dim"], model.c["rope_theta"], device)

    def eval(self):
        self.model.eval()
        return self

    def tokenize(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def detokenize(self, ids):
        return self.tok.decode(list(ids), skip_special_tokens=False)

    def token_offsets(self, text):
        return self.tok.encode(text, add_special_tokens=False).offsets

    @torch.no_grad()
    def logits(self, ids):
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        cu, mx = doc_boundaries(ids)
        cos, sin = self._rope[0][:T].repeat(B, 1), self._rope[1][:T].repeat(B, 1)
        h = self.model.hidden(ids.flatten(), cos, sin, cu, mx)
        W = self.model.lm_head.weight.to(DT)
        out = torch.empty(B * T, W.shape[0], dtype=torch.float32, device=self.device)
        for i in range(0, B * T, 4096):
            out[i:i + 4096] = (h[i:i + 4096] @ W.t()).float()
        return out.view(B, T, -1)


def load(out_dir, device):
    from tokenizers import Tokenizer
    cfg = json.load(open(os.path.join(out_dir, "config.json")))
    model = Qwen3(cfg["model"]).to(device)
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=device, weights_only=True)
    model.load_state_dict(sd)
    model.eval()
    tok = Tokenizer.from_file(os.path.join(out_dir, "tokenizer.json"))
    return _M(model, tok, torch.device(device), cfg["model"]["seq_len"])
