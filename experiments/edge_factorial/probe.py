"""Run independent, randomized authenticated-TCP probes for the factorial design."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from queue import Empty

from adaptive_planning.ba_experiment import dump, tls_material
from adaptive_planning.edge_factorial.scenario import HORIZON, Network
from adaptive_planning.resilient_tasks.runner import checked_data
from experiments.final_edge.probe import probe


def worker(args):
    for attempt in range(3):
        try:
            return probe(args, horizon=HORIZON, network=Network, probe_cap=16_000_000,
                         widths=[64]*4+[128]*20+[256]*12+[384]*4)
        except (Empty, TimeoutError, OSError) as exc:
            if attempt == 2:
                raise
            print('Probe management retry', args[2], repr(exc), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--usps-dir', type=Path, required=True)
    parser.add_argument('--processes', type=int, default=2)
    args = parser.parse_args()
    args.state.mkdir(parents=True, exist_ok=True)
    tls_material(args.state/'private_tls')
    data = checked_data(args.usps_dir)
    plan = json.loads(Path(__file__).with_name('plan.json').read_text())
    spec = plan['probes']
    cases = [(args.state, data, spec['first_seed']+i, mode)
             for i, mode in enumerate(plan['modes']*spec['traces_per_mode'])]
    with ProcessPoolExecutor(max_workers=args.processes, max_tasks_per_child=1) as pool:
        rows = [r for result in pool.map(worker, cases) for r in result]
    dump(args.state/'probes.json', dict(rows=rows, protocol=spec))


if __name__ == '__main__':
    main()
