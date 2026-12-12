"""A crossed budget and reliability design with private, reproducible impairments."""

from collections import defaultdict

import numpy as np

from ..final_edge.study import Campaign
from ..resilient_tasks.scenario import Outcome
from ..verified_tasks.windows import PAIRS
from ..verified_tasks.workload import NODES, Request


HORIZON = 40
LAST_RELEASE = 34


def requests(seed, replicas=1):
    rng = np.random.default_rng([seed, 21017, 40])
    arrivals = []
    slot = 1
    while slot <= LAST_RELEASE:
        count = 2 if rng.random() < .18+.06*(replicas-1) else 1
        for _ in range(count):
            life = int(rng.integers(8, 17))
            arrivals.append(Request(len(arrivals), int(rng.integers(2)), slot,
                                    min(HORIZON, slot+life), int(rng.choice((72, 128, 192))),
                                    int(rng.integers(2**32))))
        slot += int(rng.integers(3, 7))
    return arrivals


class Network:
    def __init__(self, seed, mode, *, shuffle=False):
        self.seed, self.mode = seed, mode
        rng = np.random.default_rng([seed, 77205, 40])
        self.speed = rng.uniform(.72, 1.24, size=4)
        self.latency = rng.uniform(.015, .110, size=4)
        context = 0
        self.contexts = []
        for _ in range(HORIZON):
            if rng.random() < .56:
                context = int(rng.choice(3, p=[.38, .36, .26]))
            self.contexts.append(context)
        start = int(rng.integers(6, 12))
        middle = int(rng.integers(17, 24))
        last = int(rng.integers(27, 33))
        faulty = rng.choice(4, size=3, replace=False)
        self.outages = (
            (start, start+int(rng.integers(5, 9)), (f'w{faulty[0]}',)),
            (middle, middle+int(rng.integers(6, 10)), (f'w{faulty[1]}', 'e1')),
            (last, last+int(rng.integers(6, 10)), (f'w{faulty[2]}', 'e2')),
        )
        self.change = middle
        self.order = list(range(1, HORIZON+1))
        if shuffle:
            # Shuffle the full hidden protocol environment within public context.
            for c in range(3):
                indices = [i for i, current in enumerate(self.contexts) if c == current]
                for i, j in zip(indices, rng.permutation(indices), strict=True):
                    self.order[i] = int(j)+1

    def slot(self, slot):
        physical = self.order[slot-1]
        rng = np.random.default_rng([self.seed, physical, 56182])
        c = self.contexts[slot-1]
        roster_rng = np.random.default_rng([self.seed, slot, 56183])
        roster = PAIRS[int(roster_rng.integers(6))]
        correlated = self.mode == 'correlated'
        after = correlated and physical >= self.change
        rates = ((2., 2.8), (1.3, 2.), (.90, 1.45)) if self.mode == 'stable' else (
            (1.55, 2.45), (.85, 1.55), (.50, .98))
        rate = float(rng.uniform(*rates[c]))
        delay = float(rng.uniform(3+4*c, 12+7*c))
        factors = self.speed*rng.uniform(.85, 1.15, 4)
        compute = self.latency*rng.uniform(.70, 1.42, 4)
        if after:
            factors *= [.70, .83, 1.10, .93]
            compute *= [2.4, 1.85, 1.08, 1.3]
        down = {role for lo, hi, roles in self.outages if correlated and lo <= physical <= hi
                for role in roles}
        probability = {'stable': 0., 'sporadic': .075, 'correlated': .055}[self.mode]
        silence = {role: float(rng.uniform(.84, 2.05)) if rng.random() < probability else 0.
                   for role in NODES}
        return c, roster, dict(network_mode='controlled', rate_MBps=rate, delay_ms=delay,
                               client_bandwidth_factors=factors.tolist(), client_compute_delay_s=compute.tolist(),
                               silence_s=silence, down_roles=sorted(down))


class SurfaceReservoir:
    """Resample joint measured outcomes with explicit sparse-cell shrinkage."""

    def __init__(self, rows, mode):
        self.exact, self.exposed, self.mode_width, self.width = (defaultdict(list) for _ in range(4))
        for row in rows:
            if row['censored']:
                continue
            c, w, e = (row[k] for k in ('context', 'width', 'exposure'))
            triplet = Outcome(row['accepted'], row['bytes'], row['elapsed_s'])
            self.width[w].append(triplet)
            if row['mode'] == mode:
                self.exact[c, w, e].append(triplet)
                self.exposed[w, e].append(triplet)
                self.mode_width[w].append(triplet)

    def sample(self, context, width, severity, uniform):
        exact = self.exact[context, width, severity]
        exposed = self.exposed[width, severity]
        mode_width = self.mode_width[width]
        if len(exact) >= 5:
            pool = exact
        elif len(exposed) >= 5:
            pool = exact*3+exposed
        elif mode_width:
            pool = exact*5+exposed*3+mode_width
        else:
            pool = self.width[width]
        if not pool:
            raise ValueError(f'No measured outcomes for width {width}')
        return pool[min(int(uniform*len(pool)), len(pool)-1)]


CAMPAIGN = Campaign(HORIZON, LAST_RELEASE, requests,
                    lambda block, replicas: Network(block['seed'], block['mode'], shuffle=block.get('shuffle', False)),
                    lambda probes, block: SurfaceReservoir(probes, block['mode']))
