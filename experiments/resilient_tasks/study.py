"""Run frozen paired tuning, validation and TCP studies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean

from adaptive_planning.ba_experiment import dump
from adaptive_planning.resilient_tasks.policy import VARIANTS
from adaptive_planning.resilient_tasks.runner import checked_data, replay, tcp
from adaptive_planning.verified_tasks.decks import canonical_hash
from adaptive_planning.verified_tasks.execution import METHODS


PLAN = Path(__file__).with_name('plan.json')
REPLAY = tuple(m for m in VARIANTS if m != 'exact_window')
COMPARATORS = (*METHODS, 'legacy16')
TCP = (*METHODS, 'full', 'selected')


def cases(plan, stage):
    if stage == 'tcp':
        for i, (seed, budget) in enumerate(zip(plan['tcp']['seeds'], plan['tcp']['budgets'], strict=True)):
            yield dict(seed=seed, budget=budget, workers=4, load=0, shift=i != 0)
    elif stage == 'tuning':
        budgets = plan['validation']['budgets']
        for i, seed in enumerate(plan['tuning']['seeds']):
            yield dict(seed=seed, budget=budgets[i % len(budgets)], workers=(4, 8, 12)[(i//2) % 3],
                       load=(i//2) % 3, shift=bool(i % 2))
    else:
        section = plan['validation']
        for i, budget in enumerate(section['budgets']):
            for j, nodes in enumerate(section['workers']):
                for k in range(section['traces_per_cell']):
                    seed = section['first_seed']+(3*i+j)*section['traces_per_cell']+k
                    yield dict(seed=seed, budget=budget, workers=nodes, load=j, shift=bool(k % 2))


def select(rows):
    by_method = {m: [r for r in rows if r['policy'] == m] for m in REPLAY}
    coverage = {m: mean(r['done']/r['requests'] for r in items) for m, items in by_method.items()}
    cost = {m: mean(r['bytes']/r['budget'] for r in items) for m, items in by_method.items()}
    # A one-half point equivalence band on the tuning set avoids fitting tiny coverage differences.
    best = max(coverage.values())
    candidates = [m for m in REPLAY if coverage[m] >= best-.005]
    return min(candidates, key=lambda m: (cost[m], m)), coverage, cost


def task(args):
    block, data, methods, cfg = args
    return replay(block, data, methods, cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['tuning', 'validation', 'tcp'])
    parser.add_argument('--usps-dir', type=Path, required=True)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--methods', nargs='+')
    parser.add_argument('--processes', type=int, default=2)
    parser.add_argument('--selection', type=Path)
    args = parser.parse_args()
    plan = json.loads(PLAN.read_text())
    plan_hash = canonical_hash(plan)
    configs = dict(VARIANTS)
    state = args.state
    state.mkdir(parents=True, exist_ok=True)
    spent = checked_data(args.usps_dir)
    blocks = [b for b in cases(plan, args.stage) if args.seed is None or b['seed'] == args.seed]
    if not blocks:
        parser.error('No traces match the requested seed')
    if args.selection:
        selection = json.loads(args.selection.read_text())
        if selection['plan_sha256'] != plan_hash:
            parser.error('Selection must use the current frozen study')
        configs['selected'] = configs[selection['candidate']]
    if args.stage == 'validation' and not args.selection:
        parser.error('Finish tuning and provide its frozen selection before validation')
    if args.stage == 'tcp':
        methods = tuple(args.methods or (m for m in TCP if m in METHODS or m in configs))
    elif args.stage == 'tuning':
        methods = tuple(args.methods or REPLAY)
    else:
        methods = tuple(args.methods or (*REPLAY, *COMPARATORS))
    if len(set(methods)) != len(methods) or set(methods)-set(COMPARATORS)-set(configs)-{'pooled_point'}:
        parser.error('Unknown or repeated method')
    if args.stage == 'tcp':
        for block in blocks:
            shift_order = block['seed'] % len(methods)
            ordered = methods[shift_order:]+methods[:shift_order]
            tcp(state, block, spent, ordered, configs, plan_hash)
        return
    signature = dict(plan_sha256=plan_hash, methods=list(methods), blocks=blocks,
                     configs={m: asdict(configs[m]) for m in methods if m in configs})
    results = []
    suffix = f'-{args.seed}' if args.seed is not None else ''
    target = state/f'{args.stage}{suffix}.json'
    if target.exists() and json.loads(target.read_text())['signature'] != signature:
        parser.error('Use a new output directory for a different invocation')
    with ProcessPoolExecutor(max_workers=args.processes) as pool:
        for batch in pool.map(task, ((b, spent, methods, configs) for b in blocks)):
            results.extend(batch)
            dump(target, dict(signature=signature, rows=results))
            print(batch[0]['seed'], [(r['policy'], r['done'], r['bytes']) for r in batch], flush=True)
    if args.stage == 'tuning' and tuple(methods) == REPLAY and len(blocks) == len(plan['tuning']['seeds']):
        candidate, scores, charges = select(results)
        dump(state/'selection.json', dict(candidate=candidate, plan_sha256=plan_hash, coverage=scores, cost=charges))


if __name__ == '__main__':
    main()
