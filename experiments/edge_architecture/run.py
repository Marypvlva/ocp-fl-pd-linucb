"""Execute preregistered matched TCP blocks with an immutable configuration."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
from pathlib import Path
from queue import Empty

from adaptive_planning.ba_experiment import dump, sources, tls_material
from adaptive_planning.edge_factorial.policies import make_policy
from adaptive_planning.edge_factorial.scenario import CAMPAIGN
from adaptive_planning.final_edge.study import paired_tcp
from adaptive_planning.resilient_tasks.runner import checked_data
from adaptive_planning.tcp_transport import ProtocolError
from adaptive_planning.verified_tasks.decks import canonical_hash
from experiments.edge_architecture.decks import signed_deck
from experiments.edge_architecture.design import plan, tcp_order
from experiments.final_edge import fedqueue


def factory(budget, calibration, setup, method, variant):
    build = fedqueue.factory if method == 'fedqueue' else make_policy
    return build(budget, calibration, setup, method, variant)


def freeze(state, protocol, probes):
    variants = dict(protocol['candidates'], **protocol['controls'])
    lock = state/'freeze.lock'
    files = state/'freeze.json'
    stamp = dict(protocol=canonical_hash(protocol), calibration=canonical_hash(probes), factory=canonical_hash(sources()),
                 policies=variants, telemetry='choose-and-planner-cpu/v1')
    stamp['signature'] = canonical_hash(stamp)
    with lock.open('a') as fd:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if files.exists():
            if json.loads(files.read_text()) != stamp:
                raise ValueError('Frozen protocol, calibration or runtime sources changed')
        else:
            dump(files, stamp)
    return stamp


def block_policies(protocol, case):
    allowed = protocol['candidates']
    if case['controls']:
        allowed = dict(allowed, **protocol['controls'])
    return list(allowed.items())


def retry_start(exc):
    if isinstance(exc, ProtocolError):
        return str(exc).startswith('Role ') and str(exc).endswith(' failed to start')
    return isinstance(exc, (Empty, TimeoutError, OSError))


def run_block(args):
    case, state, data, probes, policies, stamp = args
    seed = case['seed']
    signed_deck(state/'decks', seed, CAMPAIGN.horizon)
    with (state/f'tcp-{seed}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for retry in range(3):
            try:
                return paired_tcp(case, state, data, probes, policies, stamp['signature'],
                                  factory=factory, campaign=CAMPAIGN, measure_cpu=True)
            except (Empty, TimeoutError, OSError, ProtocolError) as exc:
                if retry == 2 or not retry_start(exc):
                    raise
                print('same-block transport management retry', seed, repr(exc), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--usps-dir', type=Path, required=True)
    parser.add_argument('--processes', type=int, default=3)
    args = parser.parse_args()
    state, data = args.state, checked_data(args.usps_dir)
    protocol = plan()
    probes = json.loads((state/'probes.json').read_text())['rows']
    if {r['seed'] for r in probes} != set(range(997001, 997007)):
        raise ValueError('The preregistered calibration panel is required')
    stamp = freeze(state, protocol, probes)
    tls_material(state/'private_tls')
    (state/'decks').mkdir(exist_ok=True)
    cases = tcp_order(protocol)
    total = sum(len(block_policies(protocol, case)) for case in cases)
    print('FROZEN', stamp['signature'], len(cases), total, flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.processes, max_tasks_per_child=1) as pool:
        futures = {pool.submit(run_block, (c, state, data, probes, block_policies(protocol, c), stamp)): c
                   for c in cases}
        for task in as_completed(futures):
            rows.extend(task.result())
            rows.sort(key=lambda r: (r['seed'], r['policy']))
            dump(state/'test.json', dict(rows=rows, signature=stamp['signature'], expected=total))
            print('PAIR', futures[task]['seed'], len(rows), total, flush=True)
    if len(rows) != total or len({(r['seed'], r['policy']) for r in rows}) != total:
        raise ValueError('Incomplete independent comparison')


if __name__ == '__main__':
    main()
