"""Orthogonal initialization (Saxe, McClelland and Ganguli 2014, arXiv:1312.6120) for every weight matrix inside the
layers: each matrix becomes the (semi-)orthogonal factor of its own reference draw (QR, sign-corrected so the result is
uniform on the Stiefel manifold), scaled to the reference matrix's Frobenius norm. All singular values are then equal;
the trainer pins matrix norms, so only the spectrum and the directions change. No new random numbers."""
import torch
import torch.nn as nn


@torch.no_grad()
def init_weights(model, cfg, seed):
    for layer in model.layers:
        for m in layer.modules():
            if isinstance(m, nn.Linear):
                w = m.weight.double()
                rows, cols = w.shape
                a = w.T if rows < cols else w                       # tall: rows >= cols
                qm, r = torch.linalg.qr(a)
                d = torch.sign(torch.diagonal(r))
                d[d == 0] = 1.0
                qm = qm * d
                s = qm.T if rows < cols else qm
                m.weight.copy_((s * (torch.linalg.norm(w) / torch.linalg.norm(s))).to(m.weight.dtype))
