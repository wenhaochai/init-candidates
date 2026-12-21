"""Unigram start for the Qwen3 baseline (option a of docs/init/value_cases/qwen3_unigram.md). Qwen3's embedding starts
at RMS 1/D, far below the 12 normed writes (RMS 1 each), so a direction planted in it never reaches the output. Here
every embedding row gets the same component C * sqrt(D) * u (u a seeded unit vector, per-element RMS C), so the final
hidden state keeps a known projection h . u ~ K; each lm_head row v is tilted by a_v * u with
a_v = (log p_v - mean log p) / K, so the start logits add the train split's unigram log-probabilities (counts beside
this file, nanotb_public dev train split, +0.5 smoothing). K per seed is measured on CPU by calibrate_unigram.py on
train-split windows at this C. Cost of the design: every token's layer-0 input is dominated by the shared vector."""
import math, os
import numpy as np
import torch

C = 1.0
K = {1: 6.9664, 2: 4.7104, 3: 5.6223}   # seed -> mean h . u at init (calibrate_unigram.py, 12-19; sd/mean 0.001-0.002)
K_DEFAULT = None


def direction(D, seed, device):
    g = torch.Generator().manual_seed(1_000_003 + seed)
    u = torch.randn(D, generator=g, dtype=torch.float64)
    return (u / u.norm()).to(device)


@torch.no_grad()
def shift(model, seed):
    D = model.embed.weight.shape[1]
    u = direction(D, seed, model.embed.weight.device)
    model.embed.weight.add_((C * math.sqrt(D) * u).to(model.embed.weight.dtype)[None, :])
    return u


@torch.no_grad()
def tilt(model, u, k):
    cnt = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "counts_train.npy")).astype(np.float64)
    lp = np.log((cnt + 0.5) / (cnt + 0.5).sum())
    a = torch.from_numpy((lp - lp.mean()) / k).to(model.lm_head.weight.device)
    model.lm_head.weight.add_((a[:, None] * u[None, :]).to(model.lm_head.weight.dtype))


@torch.no_grad()
def init_weights(model, cfg, seed):
    k = K.get(seed, K_DEFAULT)
    assert k is not None, f"no calibrated K for seed {seed}"
    tilt(model, shift(model, seed), k)
