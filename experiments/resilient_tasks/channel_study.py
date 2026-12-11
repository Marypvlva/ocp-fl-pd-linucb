"""Fresh traces for latency, cohort heterogeneity and paid-failure cost ablations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from adaptive_planning.ba_experiment import dump
from adaptive_planning.resilient_tasks.policy import VARIANTS
from adaptive_planning.resilient_tasks.runner import CHANNEL_TESTS, checked_data
from experiments.resilient_tasks.study import task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--usps-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--processes', type=int, default=1)
    parser.add_argument('--fixed-only', action='store_true')
    args = parser.parse_args()
    data = checked_data(args.usps_dir)
    cases = []
    for i, budget in enumerate((4_000_000, 6_500_000, 10_000_000)):
        for j, nodes in enumerate((4, 8, 12)):
            for k in range(2):
                cases.append(dict(seed=986001+6*i+2*j+k, budget=budget, workers=nodes, load=j, shift=bool(k)))
    methods = ('fixed_same_prefix',) if args.fixed_only else ('full', *CHANNEL_TESTS)
    rows = []
    with ProcessPoolExecutor(max_workers=args.processes) as pool:
        for batch in pool.map(task, ((c, data, methods, VARIANTS) for c in cases)):
            rows.extend(batch)
            dump(args.output, dict(rows=rows))
            print(batch[0]['seed'], [(r['policy'], r['done']) for r in batch], flush=True)


if __name__ == '__main__':
    main()
