"""Regression tests for the registered trial, causal memory and paired inference."""

import json
import unittest

import numpy as np

from adaptive_planning.edge_factorial.policies import MemoryChannel, make_policy
from adaptive_planning.edge_factorial.scenario import CAMPAIGN, HORIZON, Network
from adaptive_planning.final_edge.study import models
from adaptive_planning.resilient_tasks.runner import settle
from adaptive_planning.resilient_tasks.scenario import Outcome
from adaptive_planning.verified_tasks.workload import Request
from experiments.edge_factorial.analyse import effects, holm
from experiments.edge_factorial.run import PLAN, blocks


class FactorialTest(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads(PLAN.read_text())
        self.calibration, self.setup = models([], CAMPAIGN)

    def test_seed_families_are_disjoint_and_balanced(self):
        groups = [list(blocks(self.plan, k)) for k in ('tuning', 'test', 'replay_test')]
        all_seeds = [row['seed'] for group in groups for row in group]
        self.assertEqual(len(all_seeds), len(set(all_seeds)))
        self.assertEqual([len(g) for g in groups], [48, 36, 108])

    def test_context_conditioned_world_shuffle(self):
        trace = Network(9934, 'correlated')
        shuffled = Network(9934, 'correlated', shuffle=True)
        for t in range(1, HORIZON+1):
            c, roster, _ = trace.slot(t)
            c_alt, r_alt, truth = shuffled.slot(t)
            self.assertEqual((c, roster), (c_alt, r_alt))
            self.assertEqual(truth, trace.slot(shuffled.order[t-1])[2])
        self.assertNotEqual(trace.order, shuffled.order)
        self.assertEqual(sorted(shuffled.order), trace.order)

    def test_failure_memory_observes_only_settled_non_censored_outcome(self):
        channel = MemoryChannel(self.calibration, .6)
        pair, context = (0, 1), 0
        channel.begin(context)
        base = channel.estimates(128)[0].success
        channel.observe(128, context, pair, False, 18000, 1.8, True)
        channel.begin(context)
        self.assertAlmostEqual(base, channel.estimates(128)[0].success)
        channel.observe(128, context, pair, False, 18000, 1.8, False)
        channel.begin(context)
        self.assertLess(channel.estimates(128)[0].success, base)
        self.assertAlmostEqual(channel.estimates(128)[1].success, base)
        for _ in range(5):
            channel.begin(context)
        self.assertAlmostEqual(channel.estimates(128)[0].success, base)

    def test_cp_sat_and_profiles_run_under_common_ledgers(self):
        for method in self.plan['profiles']+self.plan['controls']:
            with self.subTest(method=method):
                budget = 750000
                scheduler = make_policy(budget, self.calibration, self.setup, method, 0)
                for t in range(1, HORIZON+1):
                    scheduler.begin(t, [Request(3, 0, 1, 15, 72, 747)] if t == 1 else [])
                    action = scheduler.choose(t, 0, (0, 1))
                    cap = scheduler.cap(t, action)
                    self.assertLessEqual(cap, budget)
                    self.assertGreaterEqual(cap, sum(scheduler.spent.values()))
                    if action:
                        self.assertEqual(action.job, 3)
                        self.assertLess(t, 15)
                    bill = min(cap-sum(scheduler.spent.values()), 50_000) if action else 0
                    settle(scheduler, action, 0, (0, 1), Outcome(False, bill, .7), False, None)
                if method == 'cp_sat':
                    self.assertGreater(scheduler.optimizations, 0)

    def test_inference_preserves_pairing_and_grid_censoring(self):
        plan = dict(self.plan, inference=dict(self.plan['inference'], samples=100))
        methods = ['lean', 'switch', *plan['controls']]
        rows = []
        for b in blocks(plan, 'test'):
            for method in methods:
                common = 4+(b['budget'] > 1e6)+b['seed'] % 3
                delta = int(method in ('lean', 'switch'))
                rows.append(dict(b, policy=method, done=common+delta, requests=10, test_loss=1.5-.1*delta,
                                 bytes=500_000, attempts=14, network_rejections=3, censored=0, failed_bytes=1000,
                                 choose_p95_ms=1.))
        result = effects(rows, plan, dict(primary={'policy': 'switch'}, chosen=dict.fromkeys(methods, 0)))
        self.assertEqual(result['profile'], 'lean')
        intervals = result['paired']['switch']['edf']['overall']['coverage']
        np.testing.assert_allclose(intervals, [.1, .1, .1])
        self.assertEqual(holm({'x': .03, 'y': .01, 'z': .9}), {'y': .03, 'x': .06, 'z': .9})
        target = next(r for r in result['targets'] if r['policy'] == 'lean'
                      and r['criterion'] == 'loss' and r['loss'] == .70)
        self.assertIsNone(target['offered'])
        self.assertEqual(target['reach_fraction'], 0.)


if __name__ == '__main__':
    unittest.main()
