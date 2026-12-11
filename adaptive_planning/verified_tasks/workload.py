"""Independent classification requests and exogenous, physically shaped links."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.datasets import load_svmlight_file
from sklearn.model_selection import train_test_split

from ..ba_experiment import expected_update, groups_for
from ..ridge_statistics import RidgeStatistics, WIDTHS, dataset_digest
from .decks import HORIZON


UNIFORM_LOSS = float(np.log(10.))
DOMAINS = ('Digits', 'USPS')
LINKS = ('fast', 'shared', 'slow')
NODES = tuple(f'{role}{i}' for role in ('w', 'e') for i in range(4))


def log_loss(logits, labels):
    return float(np.mean(logsumexp(logits, axis=1)-logits[np.arange(len(labels)), labels]))


@lru_cache(maxsize=1)
def datasets(reference: Path):
    groups, val, test = groups_for('iid')
    digits = ((np.concatenate([x for x, _ in groups]), np.concatenate([y for _, y in groups])), val, test)
    usps = []
    for name in ('usps.bz2', 'usps.t.bz2'):
        x, y = load_svmlight_file(str(reference/name), n_features=256)
        images = (x.toarray().reshape((-1, 8, 2, 8, 2)).mean(axis=(2, 4))+1)/2
        usps.append((images.reshape((-1, 64)), y.astype(int)))
    (x, y), (x_test, y_test) = usps
    classes = np.unique(y)
    x, x_val, y, y_val = train_test_split(x, np.searchsorted(classes, y), test_size=.2, stratify=y, random_state=8)
    return (digits, ((x, y), (x_val, y_val), (x_test, np.searchsorted(classes, y_test))))


@dataclass(frozen=True)
class Request:
    id: int
    domain: int
    start: int
    deadline: int
    samples: int
    projection_seed: int

    @property
    def size_level(self):
        return self.samples/192.


def requests(seed):
    rng = np.random.default_rng([seed, 140658])
    jobs = []
    start = 1
    while start <= HORIZON-11:
        domain = int(rng.integers(len(DOMAINS)))
        samples = int(rng.choice((72, 128, 192)))
        life = int(rng.integers(16, 25))
        jobs.append(Request(len(jobs), domain, start, min(HORIZON, start+life), samples, int(rng.integers(2**32))))
        start += int(rng.integers(4, 7))
    return jobs


class Catalogue:
    def __init__(self, seed, jobs, data: Path):
        self.data = datasets(data)
        self.parts, self.groups, self.models = {}, {}, {}
        self.packed_parts = [[] for _ in NODES[:4]]
        self.jobs = {job.id: job for job in jobs}
        order = 0
        for job in jobs:
            (x, y), _, _ = self.data[job.domain]
            rng = np.random.default_rng([seed, job.id, 872819])
            selected = rng.choice(len(y), size=4*job.samples, replace=False)
            selected = selected[np.argsort(y[selected], kind='stable')]
            groups = [(x[indices], y[indices]) for indices in np.split(selected, 4)]
            self.groups[job.id] = groups
            self.parts[job.id] = dict(job=job.id, start=order, stop=order+job.samples,
                                      witnesses=[dataset_digest(group) for group in groups])
            for i, group in enumerate(groups):
                self.packed_parts[i].append(group)
            order += job.samples
        self.packed = [(np.concatenate([x for x, _ in parts]), np.concatenate([y for _, y in parts]))
                       for parts in self.packed_parts]
        self.distances = []
        for _, val, _ in self.data:
            x, _ = val
            delta = x[1::2]-x[::2][:len(x[1::2])]
            distance = (delta**2).sum(axis=1)
            self.distances.append(float(np.median(distance[distance > 0.])))

    def configuration(self, job_id, width):
        job = self.jobs[job_id]
        return dict(width=width, seed=job.projection_seed, bandwidth=.6, distance=self.distances[job.domain])

    def model(self, job_id, width):
        key = job_id, width
        if key not in self.models:
            self.models[key] = RidgeStatistics(**self.configuration(job_id, width))
        return self.models[key]

    def calculate(self, job_id, width, left, right, *, test):
        job = self.jobs[job_id]
        model = self.model(job_id, width)
        weight = model.fit(left, right)
        _, (x_val, y_val), (x_test, y_test) = self.data[job.domain]
        score = model.features(x_val) @ weight
        temp = minimize_scalar(lambda scale: log_loss(score*scale, y_val), method='bounded', bounds=(.1, 200.)).x
        validation_loss = log_loss(score*temp, y_val)
        if test:
            held = model.features(x_test) @ weight
            return validation_loss, log_loss(held*temp, y_test)
        return validation_loss

    def quality_table(self, *, test):
        values = {}
        for job in self.jobs.values():
            for width in WIDTHS:
                model = self.model(job.id, width)
                groups = self.groups[job.id]
                left = expected_update(model, groups, (0, 1))
                right = expected_update(model, groups, (2, 3))
                values[job.id, width] = self.calculate(job.id, width, left, right, test=test)
        return values


def network(seed, slot, scenario):
    """Use bandwidth variation and a change of affected gateway independently of actions."""
    phase = (slot-1)//8
    block = phase//len(LINKS)
    regime_rng = np.random.default_rng([seed, block, 119670])
    context = int(regime_rng.permutation(len(LINKS))[phase % len(LINKS)])
    rng = np.random.default_rng([seed, slot, 516157])
    low, high = ((1.8, 3.2), (.64, 1.05), (.25, .48))[context]
    nominal = np.array([.59, .78, 1., .86])
    shift_slot = HORIZON//2+1
    if scenario == 'shift' and slot >= shift_slot:
        nominal = nominal[[2, 3, 0, 1]]
    factors = nominal*rng.uniform(.85, 1.15, 4)
    silence = dict.fromkeys(NODES, 0.)
    for role in ('w0', 'w1', 'w2', 'w3', 'e0', 'e1'):
        if rng.random() < (.055, .10, .145)[context]:
            silence[role] = float(rng.uniform(.10, .83))
    world = dict(network_mode='controlled', rate_MBps=float(rng.uniform(low, high)),
                 delay_ms=float(rng.uniform(3.+context*4, 18.+context*9)),
                 client_bandwidth_factors=factors.tolist(),
                 client_compute_delay_s=rng.uniform(.003, .026, 4).tolist(),
                 silence_s=silence, down_roles=[])
    return context, world
