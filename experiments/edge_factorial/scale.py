"""Measure isolated scheduler CPU time, wall latency and Python allocator peak."""

import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np

from adaptive_planning.ba_experiment import dump
from adaptive_planning.edge_factorial.policies import make_policy
from adaptive_planning.edge_factorial.scenario import CAMPAIGN
from adaptive_planning.final_edge.study import models
from experiments.final_edge.scale import measure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True)
    args = parser.parse_args()
    state = args.state
    selection = json.loads((state/'selection.json').read_text())
    probes = json.loads((state/'probes.json').read_text())['rows']
    calibration, setup = models(probes, CAMPAIGN)
    builder = partial(make_policy, strength=selection['memory']['strength'])
    # Preload the native solver outside the marginal call measurements.
    from ortools.sat.python import cp_model
    cp_model.CpSolver()
    rows = []
    for count in (2, 8, 16, 32):
        for seed in range(999001, 999007):
            order = np.random.default_rng([count, seed]).permutation(list(selection['chosen']))
            for method in order:
                variant = selection['chosen'][method]
                budget = 750000 if seed % 2 else 3000000
                stats = measure(seed, count, budget, calibration, setup, method, variant, builder=builder)
                (finished, elapsed, cpu, _), (memory_finished, _, _, peak) = stats
                rows.append(dict(seed=seed, active=count, policy=method, variant=variant, budget=budget,
                                 complete=finished, ms=elapsed, cpu_ms=cpu, memory_complete=memory_finished, peak=peak))
        dump(state/'scale.json', dict(rows=rows))
        print(count, len(rows), flush=True)


if __name__ == '__main__':
    main()
