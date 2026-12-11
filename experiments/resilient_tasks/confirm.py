"""Confirm the point-prediction profile on an additional independent grid."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from adaptive_planning.ba_experiment import dump
from adaptive_planning.resilient_tasks.policy import VARIANTS
from adaptive_planning.resilient_tasks.runner import checked_data
from experiments.resilient_tasks.study import task


METHODS = ('no_bonus', 'full', 'exact_pd', 'edf', 'cp_sat')
SEED = 987001
# This margin is for absolute coverage. All policy pairs and per-cell outcomes are retained.
NONINFERIORITY_PP = -2.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--usps-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--processes', type=int, default=1)
    args = parser.parse_args()
    data = checked_data(args.usps_dir)
    cases = []
    for i, budget in enumerate((4_000_000, 6_500_000, 10_000_000)):
        for j, nodes in enumerate((4, 8, 12)):
            for k in range(4):
                cases.append(dict(seed=SEED+12*i+4*j+k, budget=budget, workers=nodes, load=j, shift=bool(k % 2)))
    rows = []
    with ProcessPoolExecutor(max_workers=args.processes) as pool:
        for batch in pool.map(task, ((c, data, METHODS, VARIANTS) for c in cases)):
            rows.extend(batch)
            dump(args.output, dict(rows=rows, noninferiority_margin_pp=NONINFERIORITY_PP, methods=METHODS))
            print(batch[0]['seed'], [(r['policy'], r['done']) for r in batch], flush=True)


if __name__ == '__main__':
    main()
