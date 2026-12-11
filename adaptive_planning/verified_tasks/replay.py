"""Construct matched replay outcomes from measured TCP receipts."""

from collections import defaultdict
from hashlib import sha256

import numpy as np

from ..ocp_randomness import select_clients
from ..ridge_statistics import WIDTHS
from .decks import HORIZON
from .workload import Catalogue, network, requests


class Reservoir:
    def __init__(self, rows):
        self.all, self.local = defaultdict(list), defaultdict(list)
        for row in rows:
            if row['censored']:
                raise ValueError('Calibration itself was limited by the byte ceiling')
            base = row['context'], row['width']
            outcome = row['accepted'], row['bytes']
            self.all[base].append(outcome)
            self.local[base, tuple(row['roster'])].append(outcome)

    def value(self, context, width, roster, p, q):
        key = context, width
        local = self.local[key, roster]
        entries = local if p < len(local)/(len(local)+3) else self.all[key]
        return entries[min(int(q*len(entries)), len(entries)-1)]


def task_instance(seed, block, outcomes, usps):
    jobs = requests(seed)
    catalogue = Catalogue(seed, jobs, usps)
    quality = catalogue.quality_table(test=True)
    draws = np.random.default_rng([seed, 14998]).random((HORIZON, len(WIDTHS), 2))
    tape = []
    for i, draw in enumerate(draws, 1):
        roster = tuple(sorted(select_clients(sha256(f'queue_replay/{seed}/{i}'.encode()).digest(), 4, 2)))
        context = network(seed, i, block)[0]
        reservoir = outcomes[0] if block == 'stationary' or i <= HORIZON//2 else outcomes[-1]
        observations = {w: reservoir.value(context, w, roster, a, b) for w, (a, b) in zip(WIDTHS, draw, strict=True)}
        tape.append((context, roster, observations))
    return jobs, quality, tape
