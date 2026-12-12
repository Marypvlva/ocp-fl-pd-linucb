"""Hold the public action menu constant while testing optional failure memory."""

from dataclasses import replace
from itertools import groupby

import numpy as np

from ..final_edge.policies import make_policy as historical
from ..resilient_tasks.channel import Channel
from ..resilient_tasks.runner import parameters
from ..verified_tasks.windows import PAIR_ID


LOOKBACK = 5


def updated(probability, residual, age, strength):
    adjusted = probability+strength*max(0., 1-age/(LOOKBACK+1))*residual
    return float(np.clip(adjusted, .03, .97))


class MemoryChannel(Channel):
    """Correct a fixed prediction with the last uncensored residual of the same pair."""

    def __init__(self, calibration, strength):
        super().__init__(calibration, False, 0., heterogeneous=False)
        self.strength = strength
        self.step = 0
        self.recent = {}
        self.adjusted = {}

    def begin(self, context):
        super().begin(context)
        self.step += 1
        self.adjusted.clear()

    def estimates(self, width):
        if width not in self.adjusted:
            base = super().estimates(width)
            quotes = list(base)
            for pair, (step, residual) in self.recent.items():
                age = self.step-step
                if age <= LOOKBACK:
                    for context in range(3):
                        i = 6*context+pair
                        probability = updated(base[i].success, residual, age, self.strength)
                        quotes[i] = replace(base[i], success=probability, upper_success=probability)
            self.adjusted[width] = tuple(quotes)
        return self.adjusted[width]

    def observe(self, width, context, roster, accepted, bill, elapsed, censored):
        if not censored:
            pair = PAIR_ID[roster]
            base = super().estimates(width)[6*context+pair].success
            self.recent[pair] = self.step, accepted-base


def errors(prior, target):
    """Causal residual regressor on an independent probe trace."""
    calibration = dict(prior, observations=prior['observations'])
    channel = Channel(calibration, False, 0., heterogeneous=False)
    for _, trace in groupby(sorted(target, key=lambda row: (row['seed'], row['slot'])), key=lambda row: row['seed']):
        recent = {}
        for row in trace:
            if row['censored']:
                continue
            context, pair = row['context'], PAIR_ID[tuple(row['roster'])]
            channel.begin(context)
            q = channel.estimates(row['width'])[6*context+pair].success
            step, residual = recent.get(pair, (-LOOKBACK-1, 0.))
            age = row['slot']-step
            recent[pair] = row['slot'], row['accepted']-q
            yield row, q, max(0., 1-age/(LOOKBACK+1))*residual


def coefficient(fit, historical):
    # Fit the single slope on held-out trace predictions with ridge shrinkage.
    stats = []
    for seed in sorted({r['seed'] for r in fit}):
        prior = dict(historical, observations=[*historical['observations'], *(r for r in fit if r['seed'] != seed)])
        stats.extend(errors(prior, [r for r in fit if r['seed'] == seed]))
    numerator = sum(x*(r['accepted']-q) for r, q, x in stats)
    denominator = 4+sum(x*x for _, _, x in stats)
    return float(np.clip(numerator/denominator, 0., .9))


def fit_memory(probes):
    historical_calibration, _ = parameters()
    rows = []
    for seed in sorted({r['seed'] for r in probes}):
        fit = [r for r in probes if r['seed'] != seed]
        target = [r for r in probes if r['seed'] == seed]
        strength = coefficient(fit, historical_calibration)
        prior = dict(historical_calibration, observations=[*historical_calibration['observations'], *fit])
        for r, p, x in errors(prior, target):
            q = float(np.clip(p+strength*x, .03, .97))
            rows.append(dict(seed=seed, slot=r['slot'], mode=r['mode'], fitted_strength=strength,
                             observed=int(r['accepted']), prior=p, corrected=q))
    return coefficient(probes, historical_calibration), rows


def make_policy(budget, calibration, setup, method, variant, *, strength=0.):
    if method not in ('lean', 'memory'):
        return historical(budget, calibration, setup, method, variant)
    queue = historical(budget, calibration, setup, 'pooled_point', variant)
    if method == 'lean':
        queue.model.adaptive = False
    else:
        queue.model = MemoryChannel(calibration, strength)
    return queue
