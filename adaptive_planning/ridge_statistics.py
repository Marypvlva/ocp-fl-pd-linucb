"""An additive ridge-classifier workload for the exact cohort verifier."""

from hashlib import sha256
from math import isfinite

import numpy as np
from scipy.linalg import solve

from .tcp_runtime import flatten_model
from .training import Q_SCALE


STATISTIC_SCALE = .25
WIDTHS = (64, 128, 256, 384)


class RidgeStatistics:
    def __init__(self, *, width, seed, bandwidth, distance):
        if (type(width) is not int or width not in WIDTHS or type(seed) is not int
                or not 0 <= seed < 2**64 or not isfinite(bandwidth) or bandwidth <= 0.
                or not isfinite(distance) or distance <= 0.):
            raise ValueError('Invalid ridge-statistic workload')
        self.width = width
        size = width+1
        rng = np.random.default_rng(seed)
        self.frequencies = rng.normal(0, np.sqrt(2*bandwidth/distance), (64, width))
        self.phase = rng.uniform(0, 2*np.pi, width)
        self.upper = np.triu_indices(size)
        self.gram_size = len(self.upper[0])
        self.nparam = self.gram_size+size*10
        # A finite, fixed input representation is broadcast and bound to the task.
        # Padding preserves the shared TCP model-loader shape and compresses losslessly.
        self.params = [np.zeros(self.nparam)]
        self.params[0][:5] = [seed % 2**32, seed//2**32, width, bandwidth, distance]

    def features(self, x):
        trig = np.sqrt(2./self.width)*np.cos(x @ self.frequencies+self.phase)
        return np.column_stack((np.ones(len(x)), trig))

    def gradient(self, x, y):
        """Use the common exact-vector worker path for this local sufficient statistic."""
        phi = self.features(x)
        gram = (phi.T @ phi)[self.upper]
        moment = (phi.T @ np.eye(10)[y]).ravel()
        return (STATISTIC_SCALE/len(y))*np.concatenate((gram, moment))

    def update(self, vector):
        """The caller owns receipt settlement and fits only after full cohort coverage."""
        if vector.shape != (self.nparam,):
            raise ValueError('Wrong verified statistic dimension')

    def fit(self, left, right):
        """Fit from two disjoint, equally sized certified groups of clients."""
        values = (left+right)/(2*Q_SCALE*STATISTIC_SCALE)
        size = self.width+1
        gram = np.zeros((size, size))
        gram[self.upper] = values[:self.gram_size]
        gram[(self.upper[1], self.upper[0])] = values[:self.gram_size]
        regularizer = np.diag(np.r_[0., np.full(self.width, .001)])
        moments = values[self.gram_size:].reshape(size, 10)
        return solve(gram+regularizer, moments, assume_a='pos')


def dataset_digest(group):
    features, labels = group
    return sha256(features.astype('<f8', copy=False).tobytes() + labels.astype('<i8', copy=False).tobytes()).hexdigest()


def make_task(ticket, workload, model, *, partition=None):
    from .submodel import digest

    payload_hash = sha256(flatten_model(model)).hexdigest()
    task = dict(round=ticket['round'], selected=ticket['selected'], certificate_sha256=digest(ticket),
                model_sha256=payload_hash, payload_sha256=payload_hash, ridge_workload=workload)
    if partition is not None:
        task['ridge_partition'] = partition
    return task
