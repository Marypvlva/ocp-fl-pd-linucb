"""Generate the signed OCP decks for probes and final TCP traces."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

from adaptive_planning.verified_tasks.decks import generate
from experiments.edge_factorial.run import PLAN, blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--processes', type=int, default=2)
    args = parser.parse_args()
    plan = json.loads(PLAN.read_text())
    spec = plan['probes']
    seeds = list(range(spec['first_seed'], spec['first_seed']+spec['traces_per_mode']*len(plan['modes'])))
    seeds.extend(b['seed'] for b in blocks(plan, 'test'))
    directory = args.state/'decks'
    directory.mkdir(parents=True, exist_ok=True)
    create = partial(generate, directory, horizon=plan['horizon'])
    with ProcessPoolExecutor(max_workers=args.processes) as pool:
        for seed in pool.map(create, seeds):
            print(seed, flush=True)


if __name__ == '__main__':
    main()
