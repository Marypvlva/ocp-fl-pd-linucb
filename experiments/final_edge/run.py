"""Run the frozen tuning and independent acceptance protocols."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
from pathlib import Path
from queue import Empty
import re
from statistics import mean

from adaptive_planning.ba_experiment import dump, tls_material
from adaptive_planning.final_edge.policies import FAMILIES, HISTORICAL
from adaptive_planning.final_edge.scenario import blocks
from adaptive_planning.final_edge.study import paired_tcp, replay
from adaptive_planning.resilient_tasks.runner import checked_data
from adaptive_planning.tcp_transport import ProtocolError
from adaptive_planning.verified_tasks.decks import canonical_hash


PLAN = Path(__file__).with_name('plan.json')


def select(rows):
    measures = {}
    for family in FAMILIES:
        for i in range(2):
            subset = [r for r in rows if (r['policy'], r['variant']) == (family, i)]
            measures[family, i] = dict(coverage=mean(r['done']/r['requests'] for r in subset),
                                       loss=mean(r['test_loss'] for r in subset),
                                       charge=mean(r['bytes'] for r in subset))

    def best(options):
        optimum = max(measures[k]['coverage'] for k in options)
        eligible = [k for k in options if measures[k]['coverage'] >= optimum-.01]
        return min(eligible, key=lambda a: (measures[a]['loss'], measures[a]['charge'], a))

    picked = {f: best([(f, 0), (f, 1)])[1] for f in FAMILIES}
    candidate = best([(f, picked[f]) for f in (*HISTORICAL, 'switch')])[0]
    return dict(picked=picked, selected=candidate, tuning=[dict(policy=f, variant=v, **s)
                                                         for (f, v), s in measures.items()])


def job(args):
    stage, case, data, state, probes, policies, key = args
    if stage == 'tcp_validation':
        with (state/f"tcp-core-{case['seed']}.lock").open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for retry in range(3):
                try:
                    return paired_tcp(case, state, data, probes, policies, key)
                except (Empty, TimeoutError, OSError, ProtocolError) as exc:
                    if isinstance(exc, ProtocolError) and not re.fullmatch(r'Role [we][0-3] failed to start', str(exc)):
                        raise
                    print(case['seed'], 'management restart', retry, type(exc).__name__, str(exc), flush=True)
                    if retry == 2:
                        raise
    if stage == 'diagnosis':
        reference = state/'tcp'/f"{case['seed']}_fedqueue"
        if not (reference/'summary.json').is_file():
            reference = state/'tcp'/f"{case['seed']}_exact_pd"
        if not (reference/'summary.json').is_file():
            raise ValueError('Diagnosis requires an audited reference episode')
        path = reference/'rounds.jsonl'
        rosters = [tuple(json.loads(line)['roster']) for line in path.read_text().splitlines()]
        if len(rosters) != 64:
            raise ValueError('Diagnosis requires the matching audited TCP trace')
        return [dict(r, analytic=flag) for flag in (False, True)
                for r in replay(case, data, probes, policies, rosters=rosters, analytic=flag)]
    return replay(case, data, probes, policies)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['tuning', 'tcp_validation', 'virtual_validation', 'diagnosis'])
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--usps-dir', type=Path, required=True)
    parser.add_argument('--processes', type=int, default=2)
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    plan = json.loads(PLAN.read_text())
    plan_hash = canonical_hash(plan)
    state, data = args.state, checked_data(args.usps_dir)
    probes = json.loads((state/'probes.json').read_text())['rows']
    source = canonical_hash(probes)
    if args.stage == 'tuning':
        policies = [(f, i) for f in FAMILIES for i in (0, 1)]
        hold = plan['tuning']
    else:
        chosen = json.loads((state/'selection.json').read_text())
        if chosen['plan'] != plan_hash or chosen['probe'] != source:
            raise ValueError('Selection does not match the fixed plan and calibration')
        policies = list(chosen['picked'].items())
        hold = plan['tcp_validation' if args.stage == 'diagnosis' else args.stage]
    nodes = hold.get('workers', [4])
    cases = list(blocks(hold['first_seed'], hold['paths_per_cell'], (nodes,) if isinstance(nodes, int) else nodes))
    if args.stage == 'diagnosis':
        cases = [b for b in cases if b['workers'] == 4]
    if args.seed is not None:
        cases = [b for b in cases if b['seed'] == args.seed]
    if not cases:
        raise ValueError('No matching trace')
    if args.stage == 'tcp_validation':
        tls_material(state/'private_tls')
    key = canonical_hash([plan_hash, source, policies])
    target = state/(args.stage+(f'-{args.seed}' if args.seed else '')+'.json')
    results = []
    with ProcessPoolExecutor(max_workers=args.processes) as pool:
        futures = [pool.submit(job, (args.stage, b, data, state, probes, policies, key)) for b in cases]
        for future in as_completed(futures):
            batch = future.result()
            results.extend(batch)
            dump(target, dict(plan=plan_hash, probe=source, key=key, policies=policies, cases=cases, rows=results))
            print(batch[0]['seed'], [(r['policy'], r['variant'], r['done'], r['bytes']) for r in batch], flush=True)
    if args.stage == 'tuning' and args.seed is None:
        dump(state/'selection.json', dict(select(results), plan=plan_hash, probe=source))


if __name__ == '__main__':
    main()
