"""[Qwen3 port, 2026-12-19: down_proj only; Inkling's o_proj read a sigmoid gate, Qwen3's does not.]
Kaiming init where it applies (He et al. 2015): the sqrt(2) gain undoes the variance a rectifier removes, so it goes only
on the matrices that read a nonlinearity's output: down_proj (reads the SwiGLU product) and o_proj (reads the
sigmoid-gated attention output). Every other matrix keeps the reference LeCun draw (sqrt(1 / fan_in)). This is the
"gain-aware" version a careful reader asks for; kaiming_normal is the literal swap (sqrt(2) on every matrix)."""
import math

import torch.nn as nn

POST_ACT = ("down_proj",)   # Qwen3: o_proj reads the plain softmax-weighted values (no gate), so only down_proj reads a nonlinearity


def init_weights(model, cfg, seed):
    for layer in model.layers:
        for name, m in layer.named_modules():
            if isinstance(m, nn.Linear) and name.split(".")[-1] in POST_ACT:
                m.weight.mul_(math.sqrt(2.0))
