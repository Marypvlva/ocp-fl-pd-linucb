"""Compare planner latency and peak Python memory under increasing queue load."""

import argparse
import json
from pathlib import Path
import signal
from time import perf_counter_ns, process_time_ns
import tracemalloc

import numpy as np

from adaptive_planning.ba_experiment import dump
from adaptive_planning.final_edge.policies import make_policy
from adaptive_planning.final_edge.study import models
from adaptive_planning.verified_tasks.windows import PAIRS
from adaptive_planning.verified_tasks.workload import Request
from experiments.final_edge.fedqueue import METHOD, factory
from experiments.final_edge.lean import METHOD as LEAN, factory as lean_factory


class Deadline(RuntimeError):
    pass


def interrupt(*_):
    raise Deadline()


def make_snapshot(seed, count, budget, calibration, setup, method, variant, *, builder=None):
    rng = np.random.default_rng(seed)
    if builder is None:
        builder = {METHOD:factory, LEAN:lean_factory}.get(method, make_policy)
    scheduler = builder(budget, calibration, setup, method, variant)
    jobs = [Request(i, i % 2, 1, int(rng.integers(10, 23)), 128, seed+i) for i in range(count)]
    scheduler.begin(1, jobs)
    for i, job in enumerate(scheduler.jobs.values()):
        if i % 3:
            job.receipts[128] = {PAIRS[int(rng.integers(6))]}
    return scheduler


def measure(*args, builder=None):
    old = signal.signal(signal.SIGALRM, interrupt)
    observations = []
    try:
        for memory in (False, True):
            scheduler = make_snapshot(*args, builder=builder)
            if memory:
                tracemalloc.start()
            signal.setitimer(signal.ITIMER_REAL, .7 if memory else .4)
            t0 = perf_counter_ns()
            cpu0 = process_time_ns()
            completed = False
            try:
                scheduler.choose(1, args[0] % 3, (0, 1))
                completed = True
            except Deadline:
                pass
            finally:
                elapsed = (perf_counter_ns()-t0)/1e6
                cpu = (process_time_ns()-cpu0)/1e6
                signal.setitimer(signal.ITIMER_REAL, 0)
                peak = tracemalloc.get_traced_memory()[1] if memory else None
                if memory:
                    tracemalloc.stop()
            observations.append((completed, elapsed, cpu, peak))
    finally:
        signal.signal(signal.SIGALRM, old)
    return observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--fedqueue-only', action='store_true')
    group.add_argument('--lean-only', action='store_true')
    group.add_argument('--isolated', action='store_true')
    args = parser.parse_args()
    state = args.state
    selection = json.loads((state/'selection.json').read_text())
    picked = selection['picked']
    if args.fedqueue_only:
        picked = {METHOD: json.loads((state/'fedqueue_selection.json').read_text())['variant']}
    if args.lean_only:
        picked = {LEAN: json.loads((state/'lean_selection.json').read_text())['variant']}
    if args.isolated:
        for name in (METHOD, LEAN):
            picked[name] = json.loads((state/f'{name}_selection.json').read_text())['variant']
    calibration, setup = models(json.loads((state/'probes.json').read_text())['rows'])
    rows = []
    for count in (2, 8, 16, 32):
        for seed in range(995001, 995007):
            order = np.random.default_rng([count,seed]).permutation(list(picked))
            for method in order:
                variant = picked[method]
                budget = 1_900_000 if seed % 2 else 4_700_000
                stats = measure(seed, count, budget, calibration, setup, method, variant)
                (finished, elapsed, cpu, _), (memory_finished, _, _, peak) = stats
                rows.append(dict(seed=seed, active=count, method=method, variant=variant, budget=budget,
                                 complete=finished, ms=elapsed, cpu_ms=cpu, memory_complete=memory_finished, peak=peak))
        file = 'scale.json'
        if args.fedqueue_only:
            file = 'scale-fedqueue.json'
        elif args.lean_only:
            file = 'scale-lean.json'
        elif args.isolated:
            file = 'scale-isolated.json'
        dump(state/file, dict(rows=rows))
        print(count, len(rows), flush=True)


if __name__ == '__main__':
    main()
