"""Measure regret, decision latency and traced memory on shared finite states."""

import argparse
from pathlib import Path
from time import perf_counter_ns
import tracemalloc

import numpy as np

from adaptive_planning.ba_experiment import dump
from adaptive_planning.resilient_tasks.planning import StateLimit, Window


def snapshot(seed, width, span):
    rng = np.random.default_rng(seed)
    size = rng.integers(1, 12, size=width)
    masks = rng.choice([0, 0, 0, 1, 2, 4, 8, 16, 32, 21], size=width)
    active = tuple(sorted(zip(map(int, size), map(int, masks))))
    q = [(float(rng.uniform(.26, .86)), 8, int(rng.integers(2, 7))) for _ in range(6)]
    current = 5
    offers = [None]
    for i, (deadline, mask) in enumerate(active):
        if not (mask & (1 << current)):
            offers.append((i, current, bool(mask & 1), q[current][0], *q[current][1:]))
    args = (q, (np.full(span, .23), 12), span, 120, .008, [0]*span, 30)
    return args, active, offers


def measure(args, active, offers, mode, seed):
    sample_size = 0 if mode == 'exact' else int(mode)
    window = Window(*args)
    paths = window.draw(np.random.default_rng(seed), sample_size) if sample_size else None
    t0 = perf_counter_ns()
    try:
        values = window.evaluate(active, offers, paths)
    except StateLimit:
        values = None
    ms = (perf_counter_ns()-t0)/1e6
    memory = Window(*args)
    tracemalloc.start()
    try:
        memory.evaluate(active, offers, paths)
    except StateLimit:
        pass
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    # Scenario generation is useful at runtime too, so count its separate cost.
    start = perf_counter_ns()
    if sample_size:
        memory.draw(np.random.default_rng(seed), sample_size)
    draw_ms = (perf_counter_ns()-start)/1e6 if sample_size else 0.
    return values, window.states, ms+draw_ms, peak, draw_ms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    opt = parser.parse_args()
    rows = []
    for width in (2, 4, 8, 16):
        for span in (2, 4, 6, 8):
            for seed in range(985001, 985009):
                args, active, offers = snapshot(seed, width, span)
                exact_best = None
                for mode in ('exact', '12', '24', '96'):
                    values, states, ms, peak, draw_ms = measure(args, active, offers, mode, seed)
                    index = None if values is None else int(np.argmax(values))
                    if mode == 'exact':
                        exact_best = values
                    regret = None if exact_best is None else max(exact_best)-exact_best[index]
                    rows.append(dict(seed=seed, active=width, span=span, root_offers=len(offers), mode=mode,
                                     states=states, ms=ms, peak=peak, draw_ms=draw_ms,
                                     action=index, regret=regret))
            dump(opt.output, dict(rows=rows))
            print(width, span, sum(r['action'] is not None for r in rows if r['active'] == width and
                                   r['span'] == span and r['mode'] == 'exact'), flush=True)


if __name__ == '__main__':
    main()
