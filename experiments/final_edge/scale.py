"""Compare planner latency and peak Python memory under increasing queue load."""

import argparse
import json
from pathlib import Path
import signal
from time import perf_counter_ns
import tracemalloc

import numpy as np

from adaptive_planning.ba_experiment import dump
from adaptive_planning.final_edge.policies import make_policy
from adaptive_planning.final_edge.study import models
from adaptive_planning.verified_tasks.windows import PAIRS
from adaptive_planning.verified_tasks.workload import Request
from experiments.final_edge.fedqueue import METHOD, factory


class Deadline(RuntimeError):
    pass


def make_snapshot(seed, count, budget, calibration, setup, method, variant):
    rng = np.random.default_rng(seed)
    builder = factory if method == METHOD else make_policy
    scheduler = builder(budget, calibration, setup, method, variant)
    jobs = [Request(i, i % 2, 1, int(rng.integers(10, 23)), 128, seed+i) for i in range(count)]
    scheduler.begin(1, jobs)
    for i, job in enumerate(scheduler.jobs.values()):
        if i % 3:
            job.receipts[128] = {PAIRS[int(rng.integers(6))]}
    return scheduler


def measure(*args):
    old = signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(Deadline()))
    observations = []
    try:
        for memory in (False, True):
            scheduler = make_snapshot(*args)
            if memory:
                tracemalloc.start()
            signal.setitimer(signal.ITIMER_REAL, .7 if memory else .4)
            t0 = perf_counter_ns()
            completed = False
            try:
                scheduler.choose(1, args[0] % 3, (0, 1))
                completed = True
            except Deadline:
                pass
            finally:
                elapsed = (perf_counter_ns()-t0)/1e6
                signal.setitimer(signal.ITIMER_REAL, 0)
                peak = tracemalloc.get_traced_memory()[1] if memory else None
                if memory:
                    tracemalloc.stop()
            observations.append((completed, elapsed, peak))
    finally:
        signal.signal(signal.SIGALRM, old)
    return observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--fedqueue-only', action='store_true')
    args = parser.parse_args()
    state = args.state
    selection = json.loads((state/'selection.json').read_text())
    picked = selection['picked']
    if args.fedqueue_only:
        picked = {METHOD: json.loads((state/'fedqueue_selection.json').read_text())['variant']}
    calibration, setup = models(json.loads((state/'probes.json').read_text())['rows'])
    rows = []
    for count in (2, 8, 16, 32):
        for method, variant in picked.items():
            for seed in range(995001, 995007):
                budget = 1_900_000 if seed % 2 else 4_700_000
                stats = measure(seed, count, budget, calibration, setup, method, variant)
                (finished, elapsed, _), (memory_finished, _, peak) = stats
                rows.append(dict(seed=seed, active=count, method=method, variant=variant, budget=budget,
                                 complete=finished, ms=elapsed, memory_complete=memory_finished, peak=peak))
        dump(state/('scale-fedqueue.json' if args.fedqueue_only else 'scale.json'), dict(rows=rows))
        print(count, len(rows), flush=True)


if __name__ == '__main__':
    main()
