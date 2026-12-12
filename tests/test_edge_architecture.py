"""Regression checks for the fixed architecture decision and paired protocol."""

from itertools import combinations
import unittest

import numpy as np

from adaptive_planning.edge_factorial.scenario import CAMPAIGN
from adaptive_planning.final_edge.study import models
from experiments.edge_architecture.analyse import choose, stratified
from experiments.edge_architecture.design import blocks, plan
from experiments.edge_architecture.run import block_policies, factory
from experiments.edge_architecture.sensitivity import interventions, varied


class ArchitectureDesignTest(unittest.TestCase):
    def setUp(self):
        self.plan = plan()
        self.cases = list(blocks(self.plan))
        self.calibration, self.setup = models([], CAMPAIGN)

    def test_assignment_counts_and_independent_seed_ranges(self):
        natural = [b for b in self.cases if b['mode'] in self.plan['selection']['natural_modes']]
        controls = [b for b in self.cases if b['controls']]
        scarce = [b for b in natural if b['budget'] in self.plan['selection']['scarce_budgets']]
        self.assertEqual((len(self.cases), len(natural), len(scarce), len(controls)), (128, 112, 80, 36))
        self.assertEqual(sum(len(block_policies(self.plan, b)) for b in self.cases), 600)
        self.assertTrue({c['seed'] for c in self.cases}.isdisjoint(
            {r['seed'] for r in blocks(self.plan, sensitivity=True)}))

    def test_frozen_action_defaults_equal_diagnostic_defaults(self):
        for method in self.plan['candidates']:
            a = factory(950000, self.calibration, self.setup, method, 0)
            b = varied(950000, self.calibration, self.setup, method+'/base', 0)
            self.assertEqual(a.config, b.config)
            self.assertEqual(a.prefix(12), b.prefix(12))
            self.assertEqual(a.model.adaptive, b.model.adaptive)
            self.assertEqual(a.config.dual_step, .68)
            self.assertEqual(a.config.reserve_multiplier, .55)
        self.assertEqual(len(set(interventions(self.plan))), 36)

    def test_stratified_resampling_preserves_proportions(self):
        observed = np.asarray([[1., 2.], [1., 2.], [4., 5.]])
        point, samples = stratified(observed, [(1, 'a'), (1, 'a'), (2, 'b')], np.random.default_rng(42), 30)
        np.testing.assert_allclose(point, [2., 3.])
        np.testing.assert_allclose(samples, np.repeat(point[None, :], 30, axis=0))

    def test_choice_requires_all_four_noninferiority_bounds(self):
        order = self.plan['selection']['simpler_first']
        panel = {'natural': {m: {'estimates': dict(coverage=[i], loss=[.4], mb=[.6])}
                             for i, m in enumerate(order)}}
        tests = {f'{a}-{b}': {d: {'bounds': dict(coverage=[0., -.029, .01],
                                              loss=[0., -.01, .059], mb=[0., -.02, .049])}
                              for d in ('natural', 'scarce')}
                 for a, b in combinations(order, 2)}
        self.assertEqual(choose(self.plan, panel, tests)['selected'], 'lean')
        tests['lean-switch']['scarce']['bounds']['coverage'][1] = -.04001
        self.assertEqual(choose(self.plan, panel, tests)['selected'], 'pooled_point')
        tests['pooled_point-switch']['natural']['bounds']['loss'][2] = .06001
        self.assertEqual(choose(self.plan, panel, tests)['selected'], 'switch')


if __name__ == '__main__':
    unittest.main()
