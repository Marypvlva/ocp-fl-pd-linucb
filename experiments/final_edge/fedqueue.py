"""FedQueue (ICML 2026) admission and work-budget comparator."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from queue import Empty
from statistics import mean

import numpy as np

from adaptive_planning.ba_experiment import dump, tls_material
from adaptive_planning.final_edge.policies import Competitor
from adaptive_planning.final_edge.scenario import blocks
from adaptive_planning.final_edge.study import paired_tcp, replay
from adaptive_planning.resilient_tasks.runner import checked_data
from adaptive_planning.verified_tasks.decks import canonical_hash
from adaptive_planning.verified_tasks.estimates import BASE_WIDTH, UPGRADE
from adaptive_planning.verified_tasks.windows import PAIR_ID


METHOD = 'fedqueue'
SAFETY = .12
SYNC = 1.8
EWMA = .2


class FedQueueAdmission(Competitor):
    """Use EWMA wait prediction and Eq. (4) work admission with fixed receipts."""

    def __init__(self, budget, calibration, setup):
        super().__init__(budget, calibration, setup, 'fedcompass')
        self.service = {}
        self.wait = np.zeros(6)
        for width in (BASE_WIDTH, *UPGRADE):
            accepted = [r['elapsed_s'] for r in calibration['observations'] if r['width'] == width and
                        r['accepted'] and r.get('exposure') == 0 and 'elapsed_s' in r]
            self.service[width] = float(np.quantile(accepted, .25)) if accepted else .5

    def choose(self, slot, context, roster):
        self.model.begin(context)
        job_time = SYNC-self.wait[PAIR_ID[roster]]-SAFETY
        viable = [r for r in self.menu(slot, context, roster) if self.service[r.action.width] <= job_time]
        winner = max(viable, key=lambda a: (a.action.finish, a.action.fund == 'base',
                                            -self.jobs[a.action.job].job.deadline, a.value, a.action.width),
                     default=None)
        return winner.action if winner else None

    def settle_observed(self, choice, context, roster, accepted, cost, censored, loss, elapsed):
        super().settle_observed(choice, context, roster, accepted, cost, censored, loss, elapsed)
        if choice and not censored:
            i = PAIR_ID[roster]
            observed_wait = max(0., min(SYNC, elapsed)-self.service[choice.width])
            self.wait[i] = (1-EWMA)*self.wait[i]+EWMA*observed_wait


def factory(budget, calibration, setup, method, variant):
    if method != METHOD:
        raise ValueError(method)
    return FedQueueAdmission(budget, calibration, dict(setup, burst_scale=(1., .68)[variant]))


def worker(args):
    stage, case, data, state, probes, variants, signature = args
    if stage == 'tcp_validation':
        for retry in range(3):
            try:
                return paired_tcp(case, state, data, probes, variants, signature, factory=factory)
            except (Empty, TimeoutError, OSError) as exc:
                print(case['seed'], METHOD, 'management restart', retry, str(exc), flush=True)
                if retry == 2:
                    raise
    return replay(case, data, probes, variants, factory=factory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['tuning','tcp_validation','virtual_validation'])
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--usps-dir', type=Path, required=True)
    parser.add_argument('--processes', type=int, default=2)
    args = parser.parse_args()
    state, data = args.state, checked_data(args.usps_dir)
    plan = json.loads(Path(__file__).with_name('plan.json').read_text())
    probes = json.loads((state/'probes.json').read_text())['rows']
    hold = plan[args.stage]
    nodes = hold.get('workers',[4])
    cases = list(blocks(hold['first_seed'],hold['paths_per_cell'],(nodes,) if isinstance(nodes,int) else nodes))
    if args.stage == 'tuning':
        policies = [(METHOD,0),(METHOD,1)]
    else:
        saved = json.loads((state/'fedqueue_selection.json').read_text())
        policies = [(METHOD,saved['variant'])]
    signature = canonical_hash([plan,probes,policies,dict(method=METHOD,safety=SAFETY,ewma=EWMA)])
    if args.stage == 'tcp_validation':
        tls_material(state/'private_tls')
    rows = []
    with ProcessPoolExecutor(max_workers=args.processes) as pool:
        futures = [pool.submit(worker,(args.stage,b,data,state,probes,policies,signature)) for b in cases]
        for task in as_completed(futures):
            rows.extend(task.result())
            dump(state/f'fedqueue_{args.stage}.json',dict(rows=rows,policies=policies,signature=signature))
    if args.stage == 'tuning':
        variants = [[r for r in rows if r['variant']==i] for i in range(2)]
        coverage = [mean(r['done']/r['requests'] for r in rs) for rs in variants]
        eligible = [i for i in range(2) if coverage[i] >= max(coverage)-.01]
        pick = min(eligible,key=lambda i:(mean(r['test_loss'] for r in variants[i]),
                                         mean(r['bytes'] for r in variants[i]),i))
        dump(state/'fedqueue_selection.json',dict(variant=pick,coverage=coverage,method=METHOD,signature=signature))


if __name__ == '__main__':
    main()
