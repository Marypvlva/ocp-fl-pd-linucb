"""Public context with an evaluator-only trace of network impairments."""

from collections import defaultdict

import numpy as np

from ..verified_tasks.workload import NODES, Request
from ..verified_tasks.windows import PAIRS
from ..resilient_tasks.scenario import Outcome


HORIZON = 64
LAST_RELEASE = HORIZON-7
BUDGETS = (1_900_000, 3_000_000, 4_700_000)
MODES = ('moderate', 'bursty')


def blocks(first, per_cell, workers=(4,)):
    offset = 0
    for nodes in workers:
        for budget in BUDGETS:
            for mode in MODES:
                for _ in range(per_cell):
                    yield dict(seed=first+offset, budget=budget, mode=mode, workers=nodes)
                    offset += 1


def requests(seed, replicas=1):
    rng = np.random.default_rng([seed, 21017])
    result = []
    slot = 1
    while slot <= LAST_RELEASE:
        n = 2 if rng.random() < .20+.06*(replicas-1) else 1
        for _ in range(n):
            life = int(rng.integers(10, 25))
            result.append(Request(len(result), int(rng.integers(2)), slot,
                                  min(HORIZON, slot+life), int(rng.choice((72, 128, 192))),
                                  int(rng.integers(2**32))))
        slot += int(rng.integers(max(2, 4-replicas), 7))
    return result


class Network:
    def __init__(self, seed, mode, replicas=1):
        self.seed, self.burst, self.replicas = seed, mode == 'bursty', replicas
        rng = np.random.default_rng([seed, 77205])
        self.speed = rng.uniform(.68, 1.24, size=(4, replicas))
        self.latency = rng.uniform(.012, .126, size=(4, replicas))
        self.change = int(rng.integers(25, 39))
        limits = ((7, 18), (23, 36), (39, 51)) if self.burst else ((14, 38),)
        self.outages = []
        for lo, hi in limits:
            start = int(rng.integers(lo, hi))
            self.outages.append((start, start+int(rng.integers(5, 11) if self.burst else rng.integers(2, 5)),
                                 int(rng.integers(4)), int(rng.integers(replicas))))
        self.gateway = (self.change+2, self.change+9) if self.burst else (0, 0)
        self.contexts = []
        state = int(rng.integers(3))
        for _ in range(HORIZON):
            if rng.random() < .32:
                state = int(rng.choice(3, p=[.38, .36, .26]))
            self.contexts.append(state)

    def slot(self, slot):
        rng = np.random.default_rng([self.seed, slot, 56182])
        c = self.contexts[slot-1]
        roster = PAIRS[int(rng.integers(6))]
        replica = rng.integers(self.replicas, size=4)
        after = self.burst and slot >= self.change
        rate = float(rng.uniform(*((1.5, 2.45), (.68, 1.18), (.32, .62))[c]))
        delay = float(rng.uniform(5+10*c, 18+15*c))
        factors = self.speed[(np.arange(4)+int(after)) % 4, replica]*rng.uniform(.83, 1.17, 4)
        compute = self.latency[np.arange(4), replica]*rng.uniform(.65, 1.55, 4)
        if after:
            factors *= [.67, .81, 1.22, 1.05]
            compute *= [2.4, 1.8, 1.06, 1.12]
        down = {f'w{i}' for lo, hi, i, r in self.outages if lo <= slot <= hi and replica[i] == r}
        if self.gateway[0] <= slot <= self.gateway[1]:
            down.add('e1')
        silence = {role: float(rng.uniform(.25, 2.05)) if rng.random() < (.055+.038*c+.055*self.burst)
                   else 0. for role in NODES}
        world = dict(network_mode='controlled', rate_MBps=rate, delay_ms=delay,
                     client_bandwidth_factors=factors.tolist(), client_compute_delay_s=compute.tolist(),
                     silence_s=silence, down_roles=sorted(down))
        return c, roster, world


def exposure(world, roster):
    affected = any(f'w{i}' in world['down_roles'] or world['silence_s'][f'w{i}'] > .8 for i in roster)
    gateway = any(r.startswith('e') for r in world['down_roles'])
    return 2 if affected else int(gateway)


class Reservoir:
    """Resample joint admission/charge/latency outcomes conditional on exogenous exposure."""

    def __init__(self, rows):
        self.triples, self.contexts, self.widths = defaultdict(list), defaultdict(list), defaultdict(list)
        for row in rows:
            if row['censored']:
                continue
            c, w, e = (row[k] for k in ('context', 'width', 'exposure'))
            triplet = Outcome(row['accepted'], row['bytes'], row['elapsed_s'])
            self.triples[c, w, e].append(triplet)
            self.contexts[c, w].append(triplet)
            self.widths[w].append(triplet)

    def sample(self, context, width, severity, uniform):
        distinct = self.triples[context, width, severity]
        context_rows = self.contexts[context, width]
        if len(distinct) >= 5:
            pool = distinct
        elif len(context_rows) >= 5:
            pool = distinct*3+context_rows
        else:
            pool = distinct*3+context_rows*2+self.widths[width]
        if not pool:
            raise ValueError(f'No measured outcomes for width {width}')
        return pool[min(int(uniform*len(pool)), len(pool)-1)]
