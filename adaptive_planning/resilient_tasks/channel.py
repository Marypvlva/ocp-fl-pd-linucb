"""Causal estimates of on-time admission, conditional bills and admission tails."""

from dataclasses import dataclass
from math import ceil

import numpy as np

from ..ridge_statistics import WIDTHS
from ..verified_tasks.estimates import channel_features
from ..verified_tasks.windows import PAIR_ID, PAIRS


UNIT = 10_000
PROFILES = np.array([channel_features(c, r) for c in range(3) for r in PAIRS])


@dataclass(frozen=True)
class Quote:
    success: float
    upper_success: float
    accepted: int
    rejected: int
    gate: int

    @property
    def expected(self):
        return self.success*self.accepted+(1-self.success)*self.rejected

    def bins(self):
        return (ceil(self.accepted/UNIT), ceil(self.rejected/UNIT))


class Channel:
    def __init__(self, calibration, adaptive, bonus, *, lag=True, heterogeneous=True):
        self.adaptive, self.bonus = adaptive, bonus
        self.delay = np.full(len(PAIRS), .65)
        self.counts = np.array([.38, .39, .23])*10
        self.decay = .976
        self.gram, self.response, self.bills, self.anchors = {}, {}, {}, {}
        size = PROFILES.shape[1]+1
        for width in WIDTHS:
            rows = [r for r in calibration['observations'] if r['width'] == width and not r['censored']]
            self.anchors[width] = int(calibration['reserve'][str(width)])
            gram, response = 2*np.eye(size), np.zeros(size)
            # Anchor each link regime without assuming a zero probability for unseen cohorts.
            for c in range(3):
                x = np.r_[np.mean(PROFILES[c*6:c*6+6], axis=0), 0.]
                gram += 3*np.outer(x, x)
                response += 3*x*.65
            bills = [[] for _ in range(4)]
            for row in rows:
                x = np.r_[PROFILES[6*row['context']+PAIR_ID[tuple(sorted(row['roster']))]], 0.]
                gram += .65*np.outer(x, x)
                response += .65*x*row['accepted']
                bills[2*int(row['accepted'])].append(row['bytes'])
            self.gram[width], self.response[width], self.bills[width] = gram, response, bills
        self.prior = {w: (self.gram[w].copy(), self.response[w].copy()) for w in WIDTHS}
        self.lag, self.heterogeneous = lag, heterogeneous

    def features(self):
        profiles = PROFILES if self.heterogeneous else np.repeat(PROFILES.reshape(3, 6, -1).mean(axis=1), 6, axis=0)
        delays = (self.delay-.65)/1.8 if self.lag and self.heterogeneous else np.zeros(6)
        return np.column_stack((profiles, np.tile(delays, 3)))

    def begin(self, context):
        self.counts = .91*self.counts
        self.counts[context] += 1
        self.current = self.features()
        self.cache = {}

    def estimates(self, width):
        if width in self.cache:
            return self.cache[width]
        x = self.current
        solved = np.linalg.solve(self.gram[width], x.T).T
        p = np.clip(solved @ self.response[width], .03, .97)
        u = np.clip(p+self.bonus*np.sqrt(np.maximum(0, np.sum(solved*x, axis=1))), .03, .99)
        a0, a1, b0, b1 = self.bills[width]
        anchor = self.anchors[width]
        # Prior observations are kept separate from recent live costs.
        accepted = int(np.mean([.94*anchor]*5+b0[-16:]+b1[-24:]))
        rejected = int(np.mean([.65*anchor]*5+a0[-16:]+a1[-24:]))
        bills = [anchor]*6+b0[-16:]+b1[-24:]+a1[-24:]
        gate = ceil(np.quantile(bills, .90))
        self.cache[width] = tuple(Quote(float(q), float(qu), accepted, rejected, gate)
                                  for q, qu in zip(p, u, strict=True))
        return self.cache[width]

    def observe(self, width, context, roster, accepted, bill, elapsed, censored):
        if not self.adaptive:
            return
        if censored:
            # A lower bound on full charge can raise the gate only.
            if bill > self.anchors[width]:
                self.anchors[width] = bill
            return
        i = PAIR_ID[roster]
        x = self.current[6*context+i]
        prior_a, prior_b = self.prior[width]
        self.gram[width] = self.decay*self.gram[width]+(1-self.decay)*prior_a+np.outer(x, x)
        self.response[width] = self.decay*self.response[width]+(1-self.decay)*prior_b+x*accepted
        rows = self.bills[width][2*int(accepted)+1]
        rows.append(bill)
        del rows[:-24]
        if elapsed is not None:
            self.delay[i] = .74*self.delay[i]+.26*min(1.8, elapsed)
