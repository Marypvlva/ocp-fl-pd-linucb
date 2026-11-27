"""Completed-label OFUL, conditional on a stationary realizable linear mean.

Bernoulli noise is 1/2-sub-Gaussian. Delta=.05 and ||theta_a||<=2 are
DECLARED MODEL ASSUMPTIONS, not properties established for the collector data.
No delayed context reduces the radius before its reward has arrived.
"""

import numpy as np

from action_policy import ActionPolicy
from model import ARMS, SLA


class CompletedOFUL(ActionPolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.s.alpha != 0:
            raise ValueError("OFUL uses its confidence set, not SquareCB randomization")
        self.dim = 1 + self.n + len(SLA)
        self.inv = np.repeat((np.eye(self.dim) / self.s.ridge)[None], len(ARMS), axis=0)
        self.response = np.zeros((len(ARMS), self.dim))
        self.logdet_ratio = np.zeros(len(ARMS))

    def feature(self, context, c):
        x = np.zeros(self.dim)
        x[0] = 1.0
        x[1 : 1 + self.n] = -self.k / self.n / np.sqrt(self.k)
        if self.s.use_current_roster:
            x[1 + np.array(self.cohorts[context])] += 1 / np.sqrt(self.k)
        x[1 + self.n + c] = 1.0
        return x

    def _advance(self):
        ready = [item for item in self.pending if item["due"] <= self.t]
        super()._advance()
        for item in ready:
            a = item["arm"]
            x = self.feature(item["context"], item["window"])
            v = self.inv[a] @ x
            den = 1.0 + x @ v
            self.inv[a] -= np.outer(v, v) / den
            self.response[a] += x * (item["reward"] - 0.5)
            self.logdet_ratio[a] += np.log(den)

    def _predict(self, context, c):
        x = self.feature(context, c)
        mean = 0.5 + np.einsum("aij,aj,i->a", self.inv, self.response, x)
        beta = 0.5 * np.sqrt(self.logdet_ratio + 2 * np.log(len(ARMS) / 0.05))
        beta += np.sqrt(self.s.ridge) * 2.0
        radius = beta * np.sqrt(np.maximum(0.0, np.einsum("aij,i,j->a", self.inv, x, x)))
        self.current_mean, self.current_radius = np.clip(mean, 0.0, 1.0), radius
        return np.clip(mean + radius, 0.0, 1.0), np.tile(np.clip(mean, 0.0, 1.0), (3, 1))

    def decide(self, *args, **kwargs):
        result = super().decide(*args, **kwargs)
        self.last_decision.update(
            reward_mean=[self.current_mean.tolist()],
            confidence_radius=[self.current_radius.tolist()],
            confidence_assumptions=dict(
                delta=0.05, norm_bound=2.0, stationary_linear_mean=True, completed_labels_only=True
            ),
        )
        return result
