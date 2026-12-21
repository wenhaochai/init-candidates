"""Xavier init (Glorot and Bengio 2010, equation 12, normal form): every weight matrix inside the layers starts with standard
deviation sqrt(2 / (fan_in + fan_out)). The reference draw has sqrt(1 / fan_in) (LeCun), so each matrix is scaled by
sqrt(2 fan_in / (fan_in + fan_out)): 1 for a square matrix."""
import math

import torch.nn as nn


def init_weights(model, cfg, seed):
    for layer in model.layers:
        for m in layer.modules():
            if isinstance(m, nn.Linear):
                fan_out, fan_in = m.weight.shape
                m.weight.mul_(math.sqrt(2.0 * fan_in / (fan_in + fan_out)))
