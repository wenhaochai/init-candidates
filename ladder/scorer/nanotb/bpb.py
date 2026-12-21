"""Per-token bits of a model M (spec 8.2 interface) on one token sequence, with the judge's sliding windows (spec 8.3).

Windows. L = window tokens of the text = min(M.context, NANOTB_MAX_WINDOW) - (1 if M.bos_id is not None else 0);
stride S = L // 2. Window k covers ids[k*S : k*S + L]; window 0 scores all its tokens, window k >= 1 scores only the
tokens no earlier window scored (its last S tokens), so every token is scored once with at least L - S tokens of
context (all earlier tokens in window 0). Each window gets M.bos_id in front, except window 0 when the text itself
starts with bos_id (the marin chat rendering starts with <|begin_of_text|>): then ids[0] is context only and gets no
bits (NaN), as in AgenticPPL. Windows run one at a time (batch 1), in order.

Bits. The harness takes log_softmax of the model's logits itself (float32, in chunks of positions):
bits_i = (logsumexp(logits[pos]) - logits[pos, ids[i]]) / ln 2, pos = the position that predicts ids[i].
"""
import math
import os

import numpy as np
import time
import torch

LN2 = math.log(2.0)
MAX_WINDOW = int(os.environ.get("NANOTB_MAX_WINDOW", "65536"))
SPEEDRUN_MAX_WINDOW = 32768
CHUNK = 2048


def window_len(M, max_window=None):
    cap = int(max_window) if max_window is not None else int(os.environ.get("NANOTB_MAX_WINDOW", str(MAX_WINDOW)))
    min_w = int(os.environ.get("NANOTB_MIN_WINDOW", "0"))
    if min_w and int(M.context) < min_w:
        raise ValueError(f"M.context={M.context} is below NANOTB_MIN_WINDOW={min_w}")
    ctx = min(int(M.context), cap)
    L = ctx - (1 if M.bos_id is not None else 0)
    if L < 2:
        raise ValueError(f"M.context={M.context} is too small")
    return L


def plan(n, L, bos_id, first_id):
    """[(lo, hi, s, prepend)]: window ids[lo:hi], tokens ids[s:hi] scored, prepend = BOS in front."""
    S = max(1, L // 2)
    out, lo, prev = [], 0, 0
    while True:
        hi = min(n, lo + L)
        prepend = bos_id is not None and not (lo == 0 and first_id == bos_id)
        out.append((lo, hi, prev, prepend))
        if hi >= n:
            return out
        prev = hi
        lo += S


def _bits_of(logits, targets):
    """logits [T, V] (any float dtype), targets [T] -> bits [T] float64 numpy."""
    out = []
    for a in range(0, logits.shape[0], CHUNK):
        lg = logits[a:a + CHUNK].float()
        if not torch.isfinite(lg).all():
            raise FloatingPointError("non-finite logits")
        lse = torch.logsumexp(lg, dim=-1)
        tl = lg.gather(1, targets[a:a + CHUNK, None])[:, 0]
        out.append(((lse - tl) / LN2).double().cpu())
    return torch.cat(out).numpy() if out else np.zeros(0)


@torch.no_grad()
def _extras_of(logits, targets):
    """Per-position top-1 id, its probability and the entropy (bits) of the predicted distribution (dump only)."""
    t1, p1, ent = [], [], []
    for a in range(0, logits.shape[0], CHUNK):
        lg = logits[a:a + CHUNK].float()
        lp = torch.log_softmax(lg, dim=-1)
        m, i = lp.max(dim=-1)
        t1.append(i.int().cpu()); p1.append(m.exp().cpu())
        ent.append((-(lp.exp() * lp).sum(-1) / LN2).cpu())
    if not t1:
        return np.zeros(0, np.int32), np.zeros(0, np.float32), np.zeros(0, np.float32)
    return torch.cat(t1).numpy(), torch.cat(p1).numpy(), torch.cat(ent).numpy()


def token_bits(M, ids, device, max_window=None, _capture=None, _extra=None):
    """bits per token of ids (float64 numpy, NaN = no prediction); one M.logits call per window.
    _extra (dict, optional, the per-token dump): filled with arrays top1 (int32), p_top1, entropy_bits (float32) and
    window (int16, -1 = not scored) for every position; the bits themselves are computed exactly as without it."""
    n = len(ids)
    bits = np.full(n, np.nan)
    if _extra is not None:
        _extra["top1"] = np.full(n, -1, np.int32); _extra["p_top1"] = np.full(n, np.nan, np.float32)
        _extra["entropy_bits"] = np.full(n, np.nan, np.float32); _extra["window"] = np.full(n, -1, np.int16)
    if n == 0:
        return bits
    L = window_len(M, max_window=max_window)
    t = torch.as_tensor(ids, dtype=torch.long)
    for w_idx, (lo, hi, s, prepend) in enumerate(plan(n, L, M.bos_id, int(ids[0]))):
        seg = t[lo:hi]
        off = 1 if prepend else 0
        x = torch.cat([torch.tensor([M.bos_id], dtype=torch.long), seg]) if prepend else seg
        logits = M.logits(x[None].to(device))
        if logits.dim() != 3 or logits.shape[0] != 1 or logits.shape[1] != x.numel():
            raise ValueError(f"M.logits returned shape {tuple(logits.shape)} for input {tuple(x[None].shape)}")
        if _capture is not None:
            _capture["call"] += 1
            if _capture.get("saved") is None and _capture["call"] == _capture["target_call"]:
                T_w = int(x.numel())
                g_w = torch.Generator().manual_seed(int(_capture["seed"]))
                mp = int(_capture.get("max_pos", 64))
                idx_w = (torch.arange(T_w, dtype=torch.long) if T_w <= mp
                         else torch.randperm(T_w, generator=g_w)[:mp].sort().values)
                _capture["saved"] = {
                    "x": x.clone(),
                    "idx": idx_w,
                    "pre": logits[0].index_select(0, idx_w.to(logits.device)).float().detach().cpu(),
                    "T": T_w,
                }
        s_eff = max(s, lo + 1 - off)            # the first token of an un-prefixed window 0 has no prediction
        if s_eff >= hi:
            del logits
            continue
        pos = torch.arange(s_eff - lo + off - 1, hi - lo + off - 1, device=logits.device)
        tgt = t[s_eff:hi].to(logits.device)
        bits[s_eff:hi] = _bits_of(logits[0].index_select(0, pos), tgt)
        if _extra is not None:
            _tx = time.perf_counter()
            t1, p1, en = _extras_of(logits[0].index_select(0, pos), tgt)
            _extra["_seconds"] = _extra.get("_seconds", 0.0) + time.perf_counter() - _tx
            _extra["top1"][s_eff:hi] = t1; _extra["p_top1"][s_eff:hi] = p1
            _extra["entropy_bits"][s_eff:hi] = en; _extra["window"][s_eff:hi] = w_idx
        del logits
    return bits


def build_stateless_probe(M, ids, max_window=None, max_pos=64, seed=None):
    """Build a per-rank probe with random slice position, random in-vocab content, and a distinct warmup prefix so the
    probe is never equal to the first call's input or any session prefix (review R3)."""
    if not ids:
        return None
    seed = int.from_bytes(os.urandom(4), "little") if seed is None else int(seed)
    g = torch.Generator().manual_seed(seed)
    L = window_len(M, max_window=max_window)
    t = torch.as_tensor(ids, dtype=torch.long)
    n = len(t)
    hi_T = min(n, L)
    lo_T = max(1, min(hi_T, max(4, hi_T // 2)))
    T_seg = hi_T if lo_T >= hi_T else int(torch.randint(lo_T, hi_T + 1, (1,), generator=g))
    lo = 0 if n <= T_seg else int(torch.randint(0, n - T_seg + 1, (1,), generator=g))
    seg = t[lo:lo + T_seg].clone()
    start_mut = 1 if (lo == 0 and M.bos_id is not None and int(seg[0]) == M.bos_id and T_seg > 1) else 0
    span_mut = T_seg - start_mut
    if span_mut > 0:
        k_mut = max(1, span_mut // 8)
        mut_pos = start_mut + torch.randperm(span_mut, generator=g)[:k_mut]
        seg[mut_pos] = t[torch.randint(0, n, (k_mut,), generator=g)]
        if T_seg <= n and bool((seg == t[:T_seg]).all()):
            uniq = t[t != seg[start_mut]]
            if len(uniq):
                seg[start_mut] = uniq[int(torch.randint(0, len(uniq), (1,), generator=g))]
    prepend = M.bos_id is not None and not (lo == 0 and int(seg[0]) == M.bos_id)
    x = torch.cat([torch.tensor([M.bos_id], dtype=torch.long), seg]) if prepend else seg
    w_len = min(n, L, max(2, min(32, n)))
    w_seg = t[torch.randint(0, n, (w_len,), generator=g)]
    if w_len == len(seg) and bool((w_seg == seg).all()):
        uniq = t[t != w_seg[-1]]
        if len(uniq):
            w_seg = w_seg.clone()
            w_seg[-1] = uniq[0]
    w_pre = M.bos_id is not None and not (int(w_seg[0]) == M.bos_id)
    x_warm = torch.cat([torch.tensor([M.bos_id], dtype=torch.long), w_seg]) if w_pre else w_seg
    T = int(x.numel())
    idx = (torch.arange(T, dtype=torch.long) if T <= max_pos
           else torch.randperm(T, generator=g)[:max_pos].sort().values)
    return {"x": x, "x_warm": x_warm, "idx": idx, "T": T, "lo": lo, "seed": seed}


@torch.no_grad()
def stateless_probe_eval(M, probe, device):
    out = M.logits(probe["x"][None].to(device))[0]
    vals = out.index_select(0, probe["idx"].to(out.device)).float().detach().cpu()
    del out
    return vals


@torch.no_grad()
def stateless_probe_init(M, ids, device, max_window=None, max_pos=64, seed=None):
    """Evaluate a random-position, random-content probe window (preceded by a short random warmup call so the probe is
    never call #1's input); returns the probe state for stateless_probe_check."""
    probe = build_stateless_probe(M, ids, max_window=max_window, max_pos=max_pos, seed=seed)
    if probe is None:
        return None
    warm = M.logits(probe["x_warm"][None].to(device))
    del warm
    probe["pre"] = stateless_probe_eval(M, probe, device)
    return probe


@torch.no_grad()
def stateless_probe_check(M, probe, device, tol=1e-3):
    """Compare post-scoring probe logits (and optional captured mid-stream scoring window) against reference; must agree
    within `tol`."""
    if probe is None:
        return {"ok": True, "max_diff": 0.0, "tol": tol, "skipped": False, "T": 0}
    post = probe["post"] if "post" in probe else stateless_probe_eval(M, probe, device)
    pre = probe["pre"]
    if not torch.isfinite(post).all() or not torch.isfinite(pre).all():
        d = float("inf")
    else:
        d = float((post - pre).abs().max())
    win = probe.get("win")
    if win is not None:
        w_post = win["post"] if "post" in win else stateless_probe_eval(M, win, device)
        w_pre = win["pre"]
        if not torch.isfinite(w_post).all() or not torch.isfinite(w_pre).all():
            d = float("inf")
        else:
            d = max(d, float((w_post - w_pre).abs().max()))
    return {"ok": math.isfinite(d) and d <= tol, "max_diff": d, "tol": tol, "skipped": False,
            "T": probe["T"], "seed": probe.get("seed")}


@torch.no_grad()
def causal_check(M, ids, device, n_pos=4, tol=1e-3, seed=0, max_window=None, reset_fn=None):
    """Change the tokens after a position p; the logits at p and before must stay within tol. Checks a full window
    and a shorter one, keeping at most 2 model instances in memory (1 when reset_fn restores in-place). Returns
    {ok, max_diff, tol, seed, checks}."""
    g = torch.Generator().manual_seed(seed)
    L = window_len(M, max_window=max_window)
    t = torch.as_tensor(ids, dtype=torch.long)
    pool = t.clone()
    checks, worst = [], 0.0
    for T in sorted({min(L, len(t)), max(4, min(L, len(t)) // 2 + 1)}, reverse=True):
        if T > len(t) or T < 4:
            continue
        lo = int(torch.randint(0, len(t) - T + 1, (1,), generator=g))
        seg = t[lo:lo + T]
        prepend = M.bos_id is not None and not (lo == 0 and int(seg[0]) == M.bos_id)
        x = torch.cat([torch.tensor([M.bos_id], dtype=torch.long), seg]) if prepend else seg
        M_base = reset_fn() if reset_fn is not None else M
        base = M_base.logits(x[None].to(device))[0].detach()
        del M_base
        max_p = 0
        for _ in range(n_pos):
            p = int(torch.randint(0, x.numel() - 1, (1,), generator=g))
            max_p = max(max_p, p)
            x2 = x.clone()
            k = x.numel() - p - 1
            x2[p + 1:] = pool[torch.randint(0, len(pool), (k,), generator=g)]
            if bool((x2[p + 1:] == x[p + 1:]).all()):   # rare (e.g. a one-token pool); force a change
                other = pool[pool != x[p + 1]]
                x2[p + 1] = other[0] if len(other) else (x[p + 1] + 1)
            M_cur = reset_fn() if reset_fn is not None else M
            out = M_cur.logits(x2[None].to(device))[0]
            d = 0.0
            for a in range(0, p + 1, CHUNK):
                b = min(p + 1, a + CHUNK)
                b_sl, o_sl = base[a:b].float(), out[a:b].float()
                if not torch.isfinite(b_sl).all() or not torch.isfinite(o_sl).all():
                    d = float("inf")
                    break
                d = max(d, float((o_sl - b_sl).abs().max()))
            worst = max(worst, d)
            checks.append({"T": int(x.numel()), "p": p, "max_diff": d})
            del out, M_cur
        if reset_fn is not None:
            M_rep = reset_fn()
            rep = M_rep.logits(x[None].to(device))[0]
            d_rep = 0.0
            for a in range(0, max_p + 1, CHUNK):
                b = min(max_p + 1, a + CHUNK)
                b_sl, r_sl = base[a:b].float(), rep[a:b].float()
                if not torch.isfinite(b_sl).all() or not torch.isfinite(r_sl).all():
                    d_rep = float("inf")
                    break
                d_rep = max(d_rep, float((r_sl - b_sl).abs().max()))
            worst = max(worst, d_rep)
            checks.append({"T": int(x.numel()), "p": max_p, "max_diff": d_rep, "reset_repro": True})
            del rep, M_rep
        del base
    return {"ok": bool(checks) and math.isfinite(worst) and worst <= tol, "max_diff": worst, "tol": tol,
            "seed": seed, "checks": checks}
