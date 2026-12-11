"""Compare joint OCP windows with independent per-request forecasts."""

import argparse
import json
from pathlib import Path

import numpy as np

from adaptive_planning.ba_experiment import dump
from adaptive_planning.verified_tasks import execution
from adaptive_planning.verified_tasks.__main__ import DATA, load
from adaptive_planning.verified_tasks.decks import canonical_hash
from adaptive_planning.verified_tasks.estimates import BASE_WIDTH
from adaptive_planning.verified_tasks.policy import Scheduler
from adaptive_planning.verified_tasks.replay import Reservoir, task_instance
from adaptive_planning.verified_tasks.windows import best_action


def alone(horizon, paid, parts):
    """Independent chance of a complement after any required opening."""
    if not parts:
        opening = next((i for i, capacity in enumerate(horizon[:-1]) if capacity > paid), None)
        if opening is None:
            return 0.
        return alone(horizon[opening+1:], paid+1, 1)
    slots = sum(capacity > paid for capacity in horizon)
    return 1-(1-parts/6)**slots


class IndependentScheduler(Scheduler):
    """Keep the same actions, reserve and PD index while valuing requests separately."""

    def choose(self, slot, context, roster):
        active = self.active()
        unfinished = [s for s in active if BASE_WIDTH not in s.complete]
        normal, backup = self.base_offers(slot, roster, unfinished)
        if not normal:
            return self.optional(slot, context, roster, active)
        default = min(normal, key=lambda a: (-int(a.finish), self.jobs[a.job].job.deadline, a.job))
        offers = normal+backup
        if len(unfinished) < 2 or len(offers) < 2 or max(s.job.deadline for s in unfinished) <= slot:
            return default
        unit = self.quote[BASE_WIDTH]
        value = []
        for action in offers:
            state = self.jobs[action.job]
            m = len(state.receipts.get(BASE_WIDTH, ()))
            horizon = [(self.allowance('base', t)-self.spent['base'])//unit for t in range(slot+1, state.job.deadline+1)]
            before = alone(horizon, 0, m)
            after = 1. if action.finish else alone(horizon, 1, m+1)
            value.append(after-before)
        return best_action(offers, np.asarray(value), default)


def run(usps, output):
    plan = load(DATA/'benchmark_plan.json')
    calibration, setup = load(DATA/'calibration.json'), load(DATA/'setup.json')
    bank = load(DATA/'shift.json')['rows']
    reservoirs = [Reservoir(calibration['observations']), Reservoir([r for r in bank if r['slot'] > plan['horizon']//2])]
    existing = execution.policy

    def make(budget, priors, parameters, name):
        if name == 'independent':
            return IndependentScheduler(budget, priors, parameters)
        return existing(budget, priors, parameters, name)

    rows = []
    execution.policy = make
    try:
        for block in (row for row in plan['replay'] if row['budget'] == 6_000_000):
            instance = task_instance(block['seed'], block['scenario'], reservoirs, usps)
            for name in ('exact_pd', 'independent'):
                stats = execution.replay_episode(instance, block['budget'], calibration, setup, name)
                rows.append(dict(**block, policy=name, **stats))
            print(block['seed'], [(r['policy'], r['done'], r['bytes']) for r in rows[-2:]], flush=True)
    finally:
        execution.policy = existing
    dump(output, dict(plan_sha256=plan['plan_sha256'], calibration_sha256=canonical_hash(calibration), results=rows))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--usps-dir', required=True, type=Path)
    cli.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    run(args.usps_dir, args.output)
