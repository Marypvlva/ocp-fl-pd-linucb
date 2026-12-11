"""Exogenous workloads and evaluator-only impairments."""

from dataclasses import dataclass

import numpy as np

from ..ridge_statistics import WIDTHS
from ..verified_tasks.decks import HORIZON
from ..verified_tasks.windows import PAIRS
from ..verified_tasks.workload import NODES, Request


@dataclass(frozen=True)
class Outcome:
    accepted: bool
    bill: int
    elapsed: float


def jobs(seed, load):
    rng = np.random.default_rng([seed, 37012])
    rows = []
    slot = 1
    while slot <= HORIZON-8:
        count = 2 if load > 0 and rng.random() < .18*load else 1
        for _ in range(count):
            life = int(rng.integers(10, 23))
            rows.append(Request(len(rows), int(rng.integers(2)), slot,
                                min(HORIZON, slot+life), int(rng.choice((72, 128, 192))),
                                int(rng.integers(2**32))))
        slot += int(rng.integers(4-load, 8-load))
    return rows


class Network:
    def __init__(self, seed, replicas, shift):
        self.seed, self.replicas, self.shift = seed, replicas, shift
        rng = np.random.default_rng([seed, 27180])
        self.speed = rng.uniform(.53, 1.24, size=(4, replicas))
        self.compute = rng.uniform(.015, .20, size=(4, replicas))
        self.change = int(rng.integers(59, 83))
        self.outages = []
        for lo, hi in ((12, 31), (42, 59), (73, 91), (111, 130)):
            start = int(rng.integers(lo, hi))
            self.outages.append((start, start+int(rng.integers(8, 17)), int(rng.integers(4)),
                                 int(rng.integers(replicas))))
        self.gateway_down = (self.change+5, self.change+16) if shift else (29, 37)

    def slot(self, slot):
        rng = np.random.default_rng([self.seed, slot, 6178])
        context = int(np.random.default_rng([self.seed, (slot-1)//7, 306]).choice(3, p=[.38, .39, .23]))
        roster = PAIRS[int(rng.integers(len(PAIRS)))]
        replica = rng.integers(self.replicas, size=4)
        after = self.shift and slot >= self.change
        rate = float(rng.uniform(*((1.45, 2.4), (.68, 1.15), (.29, .59))[context]))
        delay = float(rng.uniform(6+9*context, 23+17*context))
        speed = self.speed[(np.arange(4)+int(after)) % 4, replica]*rng.uniform(.83, 1.17, 4)
        compute = self.compute[np.arange(4), replica]*rng.uniform(.6, 1.6, 4)
        if after:
            speed *= [.55, .82, 1.18, 1.]
            compute *= [2.4, 1.9, 1.05, 1.2]
        down = {f'w{i}' for lo, hi, i, r in self.outages if lo <= slot <= hi and replica[i] == r}
        if self.gateway_down[0] <= slot <= self.gateway_down[1]:
            down.add('e0' if after else 'e1')
        silence = {role: float(rng.uniform(.25, 2.25)) if rng.random() < (.08+.045*context)
                   else 0. for role in NODES}
        world = dict(network_mode='controlled', rate_MBps=rate, delay_ms=delay,
                     client_bandwidth_factors=speed.tolist(), client_compute_delay_s=compute.tolist(),
                     silence_s=silence, down_roles=sorted(down))
        return context, roster, world

    def potential(self, slot, roster, world, quotes):
        rng = np.random.default_rng([self.seed, slot, 16096])
        scale, interruption = rng.uniform(.82, 1.17), rng.uniform(.13, .78)
        shock = rng.random()
        workers = [f'w{i}' for i in roster]
        silence = world['silence_s']
        stopped = set(workers).intersection(world['down_roles'])
        down_edges = sum(f'e{i}' in world['down_roles'] or silence[f'e{i}'] > 1.1 for i in range(4))
        slow = min(world['client_bandwidth_factors'][i] for i in roster)*world['rate_MBps']
        outcomes = {}
        for width in WIDTHS:
            bill = round(quotes[width]*scale)
            time = (.19+max(world['client_compute_delay_s'][i] for i in roster)+
                    8*world['delay_ms']/1e3+2.35*bill/(1e6*slow)+max(silence[r] for r in workers)*.85)
            fail = stopped or time > 1.8 or down_edges >= 2 or shock < .04+.07*down_edges
            if fail:
                # A rejection or deadline can still follow substantial traffic.
                outcomes[width] = Outcome(False, round(bill*interruption), 1.8 if stopped or time > 1.8 else time)
            else:
                outcomes[width] = Outcome(True, bill, time)
        return outcomes
