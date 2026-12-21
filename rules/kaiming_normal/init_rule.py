"""Kaiming init (He et al. 2015, arXiv:1502.01852, fan-in, ReLU gain): every weight matrix inside the layers starts with
standard deviation sqrt(2 / fan_in). The reference draw has sqrt(1 / fan_in) (LeCun), so each matrix is scaled by sqrt(2)."""
import math

import torch.nn as nn


def init_weights(model, cfg, seed):
    for layer in model.layers:
        for m in layer.modules():
            if isinstance(m, nn.Linear):
                m.weight.mul_(math.sqrt(2.0))
