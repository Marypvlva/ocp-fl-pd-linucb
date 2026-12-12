"""Freeze development choices, then evaluate an independent paired panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import fcntl
import json
from pathlib import Path
from queue import Empty
from statistics import mean

from adaptive_planning.ba_experiment import dump, tls_material
from adaptive_planning.edge_factorial.policies import fit_memory, make_policy
from adaptive_planning.edge_factorial.scenario import CAMPAIGN
from adaptive_planning.final_edge.study import paired_tcp, replay
from adaptive_planning.resilient_tasks.runner import checked_data
from adaptive_planning.tcp_transport import ProtocolError
from adaptive_planning.verified_tasks.decks import canonical_hash


PLAN = Path(__file__).with_name('plan.json')
COMPLEXITY = dict(lean=0, pooled_point=1, legacy16=2, memory=3, exact_pd=4, switch=5)


def blocks(plan, stage):
    spec = plan[stage]
    seed = spec['first_seed']
    for budget in plan['budgets']:
        for mode in plan['modes']:
            for _ in range(spec['traces_per_cell']):
                yield dict(seed=seed, budget=budget, mode=mode, workers=plan['workers'])
                seed += 1


def aggregate(rows, modes):
    coverage = mean(r['done']/r['requests'] for r in rows)
    weakest = min(mean(r['done']/r['requests'] for r in rows if r['mode'] == mode) for mode in modes)
    return dict(coverage=coverage, least_mode_coverage=weakest, score=.6*coverage+.4*weakest,
                val_loss=mean(r['val_loss'] for r in rows), bytes=mean(r['bytes'] for r in rows),
                decision_ms=mean(r['choose_p95_ms'] for r in rows))


def choose(variants):
    best = max(item['score'] for item in variants)
    eligible = [r for r in variants if r['score'] >= best-.015]
    loss = min(r['val_loss'] for r in eligible)
    eligible = [r for r in eligible if r['val_loss'] <= loss+.04]
    traffic = min(r['bytes'] for r in eligible)
    eligible = [r for r in eligible if r['bytes'] <= traffic*1.03]
    return min(eligible, key=lambda r: (COMPLEXITY.get(r['policy'], 0), r['bytes'], r['variant']))


def selection(plan, probes, rows, strength, predictions):
    modes = plan['modes']
    base = [r for r in predictions if r['mode'] == 'correlated']
    brier = {key: mean((r['observed']-r[key])**2 for r in base) for key in ('prior', 'corrected')}
    candidates = plan['profiles']+plan['controls']
    variants = [dict(policy=method, variant=i, **aggregate(
        [r for r in rows if r['policy'] == method and r['variant'] == i], modes))
        for method in candidates for i in range(len(plan['tuning']['burst_scales']))]
    scores = {m: max(r['score'] for r in variants if r['policy'] == m) for m in plan['profiles']}
    gain = scores['memory']-scores['lean']
    use_memory = brier['prior']-brier['corrected'] >= .002 and gain >= .005
    profiles = [m for m in plan['profiles'] if m != 'memory' or use_memory]
    best = choose([r for r in variants if r['policy'] in profiles])
    chosen = {m: choose([r for r in variants if r['policy'] == m])['variant'] for m in profiles+plan['controls']}
    chosen[best['policy']] = best['variant']
    return dict(chosen=chosen, primary=best, tuning=variants, memory=dict(included=use_memory, strength=strength,
                correlated_brier=brier, development_score_gain=gain, cross_fitted=predictions),
                probe_hash=canonical_hash(probes), plan_hash=canonical_hash(plan))


def worker(spec):
    stage, block, state, data, probes, variants, strength, signature = spec
    seed = block['seed']
    factory = partial(make_policy, strength=strength)
    if stage != 'test':
        rows = replay(block, data, probes, variants, factory=factory, campaign=CAMPAIGN)
        if stage == 'replay_test' and block['mode'] == 'correlated':
            rows.extend(replay(dict(block, shuffle=True), data, probes, variants, factory=factory, campaign=CAMPAIGN))
        if stage == 'tuning':
            for row in rows:
                del row['test_loss']
        return rows
    with (state/f'tcp-{seed}.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for attempt in range(3):
            try:
                return paired_tcp(block, state, data, probes, variants, signature, factory=factory, campaign=CAMPAIGN)
            except (Empty, TimeoutError, OSError) as exc:
                if attempt == 2:
                    raise
                print('TCP management retry', seed, repr(exc), flush=True)
            except ProtocolError as exc:
                if attempt == 2 or not (str(exc).startswith('Role ') and str(exc).endswith(' failed to start')):
                    raise
                print('TCP role startup retry', seed, repr(exc), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['tuning', 'test', 'replay_test'])
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--usps-dir', type=Path, required=True)
    parser.add_argument('--processes', type=int, default=2)
    args = parser.parse_args()
    state, data = args.state, checked_data(args.usps_dir)
    plan = json.loads(PLAN.read_text())
    probes = json.loads((state/'probes.json').read_text())['rows']
    frozen = state/'selection.json'
    if args.stage == 'tuning':
        if frozen.exists():
            raise ValueError('Tuning is frozen. Use a fresh state directory to rerun it.')
        strength, predictions = fit_memory(probes)
        policies = [(m, i) for m in plan['profiles']+plan['controls']
                    for i in range(len(plan['tuning']['burst_scales']))]
    else:
        selected = json.loads(frozen.read_text())
        if (selected['probe_hash'], selected['plan_hash']) != (canonical_hash(probes), canonical_hash(plan)):
            raise ValueError('Confirmatory data require the frozen protocol and probes')
        strength = selected['memory']['strength']
        policies = list(selected['chosen'].items())
    if args.stage == 'test':
        tls_material(state/'private_tls')
    signature = canonical_hash([plan, probes, sorted(policies), strength])
    cases = list(blocks(plan, args.stage))
    if args.stage == 'test':
        # Interleave cells to prevent host load drift from tracking one regime or budget.
        cases = sorted(cases, key=lambda row: canonical_hash([16314, row]))
    specs = [(args.stage, b, state, data, probes, policies, strength, signature) for b in cases]
    rows = []
    with ProcessPoolExecutor(max_workers=args.processes,
                             max_tasks_per_child=1 if args.stage == 'test' else None) as pool:
        futures = {pool.submit(worker, spec): spec[1]['seed'] for spec in specs}
        for task in as_completed(futures):
            rows.extend(task.result())
            rows.sort(key=lambda r: (r['seed'], r['policy'], r.get('shuffle', False), r['variant']))
            dump(state/f'{args.stage}.json', dict(rows=rows, signature=signature, policies=policies))
            if args.stage == 'test' or len(rows) % (4*len(policies)) == 0:
                print(args.stage, futures[task], len(rows), flush=True)
    if args.stage == 'tuning':
        dump(frozen, selection(plan, probes, rows, strength, predictions))


if __name__ == '__main__':
    main()
