"""Normalized local updates for a fixed-frame FedAvg aggregation."""

from copy import copy
import time

import numpy as np


LOCAL_STEPS = (1, 2, 4)


def mean_local_gradient(model, X, y, steps, *, delay_s=0.):
    from .training import Q_SCALE

    if type(steps) is not int or steps not in LOCAL_STEPS:
        raise ValueError('Unsupported local step count')
    if steps == 1:
        if delay_s:
            time.sleep(delay_s)
        return model.gradient(X, y)

    local = copy(model)
    local.params = [p.copy() for p in model.params]
    total = np.zeros(model.nparam, dtype=np.float64)
    for step in range(steps):
        if delay_s:
            time.sleep(delay_s)
        gradient = local.gradient(X, y)
        total += gradient
        if step + 1 < steps:
            local.update(gradient * Q_SCALE)
    return total / steps
