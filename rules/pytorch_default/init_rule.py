"""PyTorch's nn.Linear default (reset_parameters: kaiming_uniform_ with a = sqrt(5), i.e. U(-1/sqrt(fan_in), 1/sqrt(fan_in)),
SD 1/sqrt(3 fan_in)) for every weight matrix inside the layers. The reference draw has SD 1/sqrt(fan_in) (LeCun), so each
matrix is scaled by 1/sqrt(3); the draw stays the reference's truncated normal, only its size is PyTorch's."""
import math

import torch.nn as nn


def init_weights(model, cfg, seed):
    for layer in model.layers:
        for m in layer.modules():
            if isinstance(m, nn.Linear):
                m.weight.mul_(1.0 / math.sqrt(3.0))
