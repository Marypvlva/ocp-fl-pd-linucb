"""Create independent signed OCP decks in the paired execution order."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import fcntl

from adaptive_planning.verified_tasks.decks import generate
from experiments.edge_architecture.design import plan, tcp_order


def signed_deck(directory, seed, horizon):
    with (directory/f'{seed}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return generate(directory, seed, horizon=horizon)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--processes', type=int, default=2)
    args = parser.parse_args()
    protocol = plan()
    directory = args.state/'decks'
    directory.mkdir(parents=True, exist_ok=True)
    create = partial(signed_deck, directory, horizon=protocol['horizon'])
    with ProcessPoolExecutor(max_workers=args.processes) as workers:
        for seed in workers.map(create, [row['seed'] for row in tcp_order(protocol)]):
            print(seed, flush=True)


if __name__ == '__main__':
    main()
