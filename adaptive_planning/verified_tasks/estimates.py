"""Receipt and quality estimates calibrated on the same TCP evidence."""

from math import sqrt
from statistics import median

import numpy as np

from ..ridge_statistics import WIDTHS
from .workload import UNIFORM_LOSS


BASE_WIDTH = 128
UPGRADE = (256, 384)


OUTCOME_UNIT = 250_000.


def channel_features(context, roster):
    conditions = np.eye(3)[context]
    membership = np.array([float(i in roster)-.5 for i in range(4)])
    return np.r_[conditions, membership, membership*(context != 0)]


def quality_features(domain, samples, width):
    disc = np.eye(len(WIDTHS))[WIDTHS.index(width)]
    return np.r_[disc, domain*disc, samples/192.]


def update_moments(gram, response, x, outcome, weight=1.):
    gram += weight*np.outer(x, x)
    response += weight*x[:, None]*np.atleast_1d(outcome)


class LinearReceipts:
    def __init__(self, rows, alpha):
        self.alpha = alpha
        n = len(channel_features(0, (0, 1)))
        self.gram = {w: 1.5*np.eye(n) for w in WIDTHS}
        self.response = {w: np.zeros((n, 2)) for w in WIDTHS}
        for width in WIDTHS:
            # Weak anchoring of the probabilities and of full receipt size.
            xs = [channel_features(context, (0, 1)) + channel_features(context, (2, 3)) for context in range(3)]
            good = [r['bytes'] for r in rows if r['width'] == width and r['accepted']]
            for x in xs:
                self.response[width] += .75*x[:, None]*np.array([.72, median(good)/OUTCOME_UNIT])
        for row in rows:
            self.observe(row['width'], row['context'], row['roster'], row['accepted'], row['bytes'], weight=.35)

    def estimate(self, width, context, roster, bonus):
        x = channel_features(context, roster)
        solved = np.linalg.solve(self.gram[width], x)
        q, cost = solved @ self.response[width]
        optimism = self.alpha*sqrt(max(0., solved @ x)) if bonus else 0.
        return float(np.clip(q, .02, 1.)), float(np.clip(q+optimism, .02, 1.)), float(max(3000., cost*OUTCOME_UNIT))

    def observe(self, width, context, roster, accepted, spent, *, weight=1.):
        x = channel_features(context, roster)
        update_moments(self.gram[width], self.response[width], x,
                       [float(accepted), spent/OUTCOME_UNIT], weight=weight)


class LinearQuality:
    def __init__(self, rows):
        dimension = len(quality_features(0, 128, 128))
        self.gram = .30*np.eye(dimension)
        self.response = np.zeros((dimension, 1))
        for row in rows:
            self.observe(row['domain'], row['samples'], row['width'], row['loss'], weight=.55)
        self.fitted = np.linalg.solve(self.gram, self.response)[:, 0]

    def estimate(self, job, width):
        x = quality_features(job.domain, job.samples, width)
        return float(np.clip(self.fitted @ x, 0., 1.))

    def observe(self, domain, samples, width, loss, *, weight=1.):
        x = quality_features(domain, samples, width)
        value = (UNIFORM_LOSS-loss)/UNIFORM_LOSS
        update_moments(self.gram, self.response, x, value, weight=weight)
        self.fitted = np.linalg.solve(self.gram, self.response)[:, 0]


def gain_features(domain, size, baseline, width):
    wide = float(width == max(UPGRADE))
    loss = baseline/UNIFORM_LOSS
    return np.array([1., wide, domain, size/192., loss, domain*wide, loss*wide])


class PairedQualityGain:
    """Learn validation improvements conditional on the actual base model."""

    def __init__(self, rows):
        dimension = len(gain_features(0, 128, .30, 256))
        self.gram = .30*np.eye(dimension)
        self.response = np.zeros(dimension)
        residuals = []
        for offset in range(0, len(rows), len(WIDTHS)):
            family = {row['width']: row for row in rows[offset:offset+len(WIDTHS)]}
            for width in UPGRADE:
                row = family[width]
                before = family[BASE_WIDTH]['loss']
                x = gain_features(row['domain'], row['samples'], before, width)
                target = self.observe(x, before, row['loss'])
                residuals.append((x, target))
        fit = np.linalg.solve(self.gram, self.response)
        self.scale = float(np.sqrt(np.mean([(x @ fit-target)**2 for x, target in residuals])))

    def observe(self, x, before, after):
        gain = max(0., before-after)/UNIFORM_LOSS
        self.gram += np.outer(x, x)
        self.response += x*gain
        return gain

    def estimate(self, state, width, alpha):
        x = gain_features(state.job.domain, state.job.samples, state.base_loss, width)
        inverse = np.linalg.solve(self.gram, x)
        already_improved = (state.base_loss-state.best_loss)/UNIFORM_LOSS
        upper = inverse @ self.response+alpha*self.scale*np.sqrt(max(0., x @ inverse))
        return max(0., upper-already_improved)


class TerminalGain:
    """One ridge model of realised gain relative to today's deployed model."""

    def __init__(self, rows):
        dimension = len(gain_features(0, 128, .30, 256))
        self.gram = .30*np.eye(dimension)
        self.response = np.zeros(dimension)
        prior = []
        for offset in range(0, len(rows), len(WIDTHS)):
            family = {row['width']: row for row in rows[offset:offset+len(WIDTHS)]}
            base = family[BASE_WIDTH]
            for target in UPGRADE:
                for current in (BASE_WIDTH, *UPGRADE):
                    before = family[current]['loss']
                    if current != target and (current == BASE_WIDTH or before < base['loss']):
                        features, label = self.observe(base['domain'], base['samples'], target, before, family[target]['loss'])
                        prior.append((features, label))
        estimate = np.linalg.solve(self.gram, self.response)
        self.scale = sqrt(np.mean([(x @ estimate-y)**2 for x, y in prior]))

    def observe(self, domain, samples, target, before, after):
        x = gain_features(domain, samples, before, target)
        reward = np.clip((before-after)/UNIFORM_LOSS, 0., 1.)
        self.gram += np.outer(x, x)
        self.response += x*reward
        return x, reward

    def estimate(self, state, width, reach, alpha):
        x = reach*gain_features(state.job.domain, state.job.samples, state.best_loss, width)
        inverse = np.linalg.solve(self.gram, x)
        raw = inverse @ self.response+alpha*self.scale*sqrt(max(0., x @ inverse))
        return float(np.clip(raw, 0., reach*min(1., state.best_loss/UNIFORM_LOSS)))
