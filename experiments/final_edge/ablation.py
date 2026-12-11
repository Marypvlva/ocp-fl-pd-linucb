"""Mechanism checks on a separate calibrated replay panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
from pathlib import Path

from adaptive_planning.ba_experiment import dump
from adaptive_planning.final_edge.policies import SwitchPlanner, make_policy
from adaptive_planning.final_edge.scenario import blocks
from adaptive_planning.final_edge.study import replay
from adaptive_planning.resilient_tasks.policy import ResilientScheduler
from adaptive_planning.resilient_tasks.runner import checked_data


class StaticWindows(SwitchPlanner):
    planning_size = ResilientScheduler.planning_size
    window_values = staticmethod(ResilientScheduler.window_values)


class FixedPace(SwitchPlanner):
    settle_observed = ResilientScheduler.settle_observed


class ZeroPrice(SwitchPlanner):
    def settle_observed(self, *args):
        super().settle_observed(*args)
        self.price = 0.


CONTROLS = ('switch', 'static_windows', 'fixed_pace', 'fixed_reserve', 'zero_price', 'frozen', 'ucb')


def build(budget, calibration, setup, method, variant):
    if method == 'switch':
        return make_policy(budget, calibration, setup, 'switch', variant)
    setup = dict(setup, burst_scale=(1., .68)[variant])
    if method == 'static_windows':
        return StaticWindows(budget, calibration, setup)
    if method == 'fixed_pace':
        return FixedPace(budget, calibration, setup)
    if method == 'zero_price':
        planner = ZeroPrice(budget, calibration, setup)
        planner.price = 0.
        return planner
    planner = SwitchPlanner(budget, calibration, setup)
    if method == 'fixed_reserve':
        planner.config = replace(planner.config, reserve=False)
        planner.common_pacing = True
    elif method == 'frozen':
        planner.model.adaptive = False
    elif method == 'ucb':
        planner.model.bonus = .12
    return planner


def job(args):
    case, data, probes, variant = args
    return replay(case, data, probes, [(f, variant) for f in CONTROLS], factory=build)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--usps-dir', type=Path, required=True)
    parser.add_argument('--processes', type=int, default=2)
    args = parser.parse_args()
    state = args.state
    data = checked_data(args.usps_dir)
    probes = json.loads((state/'probes.json').read_text())['rows']
    selection = json.loads((state/'selection.json').read_text())
    cases, rows = list(blocks(994501, 4)), []
    with ProcessPoolExecutor(max_workers=args.processes) as pool:
        tasks = [pool.submit(job, (c, data, probes, selection['picked']['switch'])) for c in cases]
        for task in as_completed(tasks):
            rows.extend(task.result())
            dump(state/'ablation.json', dict(cases=cases, policies=CONTROLS, rows=rows))
            print(len(rows), flush=True)


if __name__ == '__main__':
    main()
