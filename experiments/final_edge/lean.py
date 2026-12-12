"""Independently verify the simpler, fixed-oracle profile."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
from pathlib import Path
from queue import Empty
from statistics import mean

from adaptive_planning.ba_experiment import dump, tls_material
from adaptive_planning.final_edge.policies import make_policy
from adaptive_planning.final_edge.scenario import blocks
from adaptive_planning.final_edge.study import paired_tcp, replay
from adaptive_planning.resilient_tasks.runner import checked_data
from adaptive_planning.verified_tasks.decks import canonical_hash


METHOD = 'lean'


def factory(budget, calibration, setup, method, variant):
    if method != METHOD:
        raise ValueError(method)
    queue = make_policy(budget, calibration, setup, 'pooled_point', variant)
    queue.model.adaptive = False
    return queue


def worker(args):
    stage, case, data, state, probes, variants, signature = args
    if stage == 'virtual_validation' or stage == 'tuning':
        return replay(case, data, probes, variants, factory=factory)
    with (state/f"tcp-lean-{case['seed']}.lock").open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for retry in range(3):
            try:
                return paired_tcp(case, state, data, probes, variants, signature, factory=factory)
            except (Empty, TimeoutError, OSError) as exc:
                print(case['seed'], METHOD, 'management restart', retry, str(exc), flush=True)
                if retry == 2:
                    raise
    raise AssertionError('Unexpected recovery state')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['tuning','tcp_validation','virtual_validation'])
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--usps-dir', type=Path, required=True)
    parser.add_argument('--processes', type=int, default=2)
    args = parser.parse_args()
    state, data = args.state, checked_data(args.usps_dir)
    plan = json.loads(Path(__file__).with_name('plan.json').read_text())
    protocol = json.loads(Path(__file__).with_name('lean_protocol.json').read_text())
    probes = json.loads((state/'probes.json').read_text())['rows']
    hold = plan[args.stage]
    nodes = hold.get('workers',[4])
    cases = list(blocks(hold['first_seed'],hold['paths_per_cell'],(nodes,) if isinstance(nodes,int) else nodes))
    if args.stage == 'tuning':
        policies = [(METHOD,0),(METHOD,1)]
    else:
        saved = json.loads((state/'lean_selection.json').read_text())
        policies = [(METHOD,saved['variant'])]
    signature = canonical_hash([plan,probes,policies,protocol])
    if args.stage == 'tcp_validation':
        tls_material(state/'private_tls')
    rows = []
    with ProcessPoolExecutor(max_workers=args.processes) as pool:
        futures = [pool.submit(worker,(args.stage,b,data,state,probes,policies,signature)) for b in cases]
        for task in as_completed(futures):
            rows.extend(task.result())
            dump(state/f'lean_{args.stage}.json',dict(rows=rows,policies=policies,signature=signature))
    if args.stage == 'tuning':
        variants = [[r for r in rows if r['variant']==i] for i in range(2)]
        coverage = [mean(r['done']/r['requests'] for r in rs) for rs in variants]
        eligible = [i for i in range(2) if coverage[i] >= max(coverage)-.01]
        pick = min(eligible,key=lambda i:(mean(r['test_loss'] for r in variants[i]),
                                         mean(r['bytes'] for r in variants[i]),i))
        dump(state/'lean_selection.json',dict(variant=pick,coverage=coverage,method=METHOD,signature=signature))


if __name__ == '__main__':
    main()
