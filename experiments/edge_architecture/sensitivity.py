"""One-factor-at-a-time replay diagnostics kept separate from TCP selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
from pathlib import Path
from types import MethodType

from adaptive_planning.ba_experiment import dump
from adaptive_planning.edge_factorial.scenario import CAMPAIGN
from adaptive_planning.final_edge.study import replay
from adaptive_planning.resilient_tasks.policy import ResilientScheduler
from adaptive_planning.resilient_tasks.runner import checked_data
from adaptive_planning.verified_tasks.decks import canonical_hash
from experiments.edge_architecture.design import blocks, plan
from experiments.edge_architecture.run import factory


def interventions(protocol):
    spec = protocol['sensitivity']
    for method, variant in protocol['candidates'].items():
        yield f'{method}/base', variant
        samples = spec['switch_first_batch'] if method == 'switch' else spec['mc_samples']
        for n in samples:
            if n != (12 if method == 'switch' else 24):
                yield f'{method}/samples/{n}', variant
        for multiplier in spec['reserve_sqrt_multiplier']:
            if multiplier != .55:
                yield f'{method}/reserve/{multiplier}', variant
        for step in spec['price_step']:
            if step != .68:
                yield f'{method}/dual/{step}', variant
        if spec['reserve_bypass_replay_only']:
            yield f'{method}/no-reserve', variant
    for name in spec['switch_ablation_replay_only']:
        yield f'switch/{name}', protocol['candidates']['switch']


def varied(budget, calibration, setup, label, variant):
    method, factor, *value = label.split('/')
    scheduler = factory(budget, calibration, setup, method, variant)
    if factor == 'samples':
        n = int(value[0])
        if method == 'switch':
            scheduler.mc_batch = n
        else:
            scheduler.config = replace(scheduler.config, samples=n)
    elif factor == 'reserve':
        scheduler.config = replace(scheduler.config, reserve_multiplier=float(value[0]))
    elif factor == 'no-reserve':
        # Leave the common prefix and dispatch menu in force, zero protection for refinements.
        scheduler.protected = lambda active, upcoming: 0
    elif factor == 'dual':
        step = float(value[0])
        scheduler.config = replace(scheduler.config, dual_step=step)
        if not step:
            scheduler.price = 0.
    elif factor == 'fixed_24_and_span_4_with_rolling_pace':
        scheduler.planning_size = MethodType(ResilientScheduler.planning_size, scheduler)
        scheduler.window_values = ResilientScheduler.window_values
    elif factor == 'switching_with_fixed_pace':
        scheduler.settle_observed = MethodType(ResilientScheduler.settle_observed, scheduler)
    elif factor != 'base':
        raise ValueError(f'Unregistered sensitivity diagnostic {label}')
    return scheduler


def evaluate(spec):
    block, data, probes, arms = spec
    return replay(block, data, probes, arms, factory=varied, campaign=CAMPAIGN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--usps-dir', type=Path, required=True)
    parser.add_argument('--processes', type=int, default=1)
    args = parser.parse_args()
    protocol = plan()
    state, data = args.state, checked_data(args.usps_dir)
    probes = json.loads((state/'probes.json').read_text())['rows']
    arms = list(interventions(protocol))
    ordered = list(blocks(protocol, sensitivity=True))
    identity = canonical_hash([protocol, probes, arms])
    print('Independent replay only', len(ordered), len(arms), identity, flush=True)
    output = state/'sensitivity.json'
    rows = []
    done = set()
    if output.exists():
        saved = json.loads(output.read_text())
        if saved['signature'] != identity:
            raise ValueError('Sensitivity inputs differ from the checkpoint')
        rows = saved['rows']
        done = {r['seed'] for r in rows}
    with ProcessPoolExecutor(max_workers=args.processes) as workers:
        futures = {workers.submit(evaluate, (b, data, probes, arms)): b['seed']
                   for b in ordered if b['seed'] not in done}
        for task in as_completed(futures):
            rows.extend(task.result())
            rows.sort(key=lambda r: (r['seed'], r['policy']))
            if len(rows) % (6*len(arms)) == 0:
                dump(output, dict(rows=rows, signature=identity, arms=arms))
                print(futures[task], len(rows), flush=True)
    if len(rows) != len(ordered)*len(arms):
        raise ValueError('Incomplete sensitivity experiment')
    dump(output, dict(rows=rows, signature=identity, arms=arms))


if __name__ == '__main__':
    main()
