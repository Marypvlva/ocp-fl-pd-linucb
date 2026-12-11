import unittest

import numpy as np

from adaptive_planning.resilient_tasks.channel import Channel
from adaptive_planning.resilient_tasks.planning import StateLimit, Window
from adaptive_planning.resilient_tasks.policy import ResilientScheduler
from adaptive_planning.resilient_tasks.runner import parameters
from adaptive_planning.resilient_tasks.scenario import Network
from adaptive_planning.verified_tasks.policy import Choice
from adaptive_planning.verified_tasks.workload import Request


class WindowTest(unittest.TestCase):
    def window(self, limit=14_000):
        return Window([(1., 1, 1)]*6, ((0.,), 3), 1, 8, 0., (0,), 9, limit)

    def test_exact_conditions_on_failed_paid_attempt(self):
        actions = [None, (0, 5, True, .6, 3, 1)]
        skip, try_now = self.window().evaluate(((1, 1),), actions)
        self.assertAlmostEqual(skip, 1/6)
        self.assertAlmostEqual(try_now, .6+.4/6)

    def test_common_draws_converge_to_exact(self):
        window = self.window()
        actions = [None, (0, 5, True, .6, 3, 1)]
        paths = window.draw(np.random.default_rng(42), 9000)
        values = window.evaluate(((1, 1),), actions, paths)
        exact = window.evaluate(((1, 1),), actions)
        for actual, expected in zip(values, exact, strict=True):
            self.assertAlmostEqual(actual, expected, delta=.015)

    def test_state_cutoff_is_explicit(self):
        with self.assertRaises(StateLimit):
            self.window(limit=0).evaluate(((1, 1),), [None])

    def test_unreleased_bytes_are_unavailable(self):
        window = Window([(1., 1, 1)]*6, ((0.,), 3), 1, 8, 0., (8,), 9)
        self.assertEqual(window.evaluate(((1, 1),), [None]), [0.])


class ReserveTest(unittest.TestCase):
    def setUp(self):
        self.calibration, self.setup = parameters()

    def test_reserve_protects_base_and_only_limits_discretionary_bytes(self):
        queue = ResilientScheduler(1_200_000, self.calibration, self.setup)
        queue.begin(1, [Request(0, 0, 1, 15, 72, 1)])
        action = queue.choose(1, 0, (0, 1))
        self.assertIsNotNone(action)
        self.assertGreater(queue.reserve, 0)
        discretionary = Choice(0, 256, None, 'extra')
        self.assertGreater(queue.cap(1, action), queue.cap(1, discretionary))
        queue.settle_observed(action, 0, (0, 1), False, 32_000, False, None, 1.8)
        self.assertEqual(queue.charged, 32_000)
        self.assertEqual(queue.jobs[0].receipts, {})

    def test_censored_attempt_is_not_a_network_label(self):
        model = Channel(self.calibration, True, .12)
        model.begin(2)
        before = model.gram[128].copy()
        model.observe(128, 2, (0, 1), False, 10_000, 1.8, True)
        np.testing.assert_array_equal(model.gram[128], before)
        model.observe(128, 2, (0, 1), False, 10_000, 1.8, False)
        self.assertFalse(np.array_equal(before, model.gram[128]))
        self.assertGreater(model.delay[0], .65)

    def test_impairments_are_persistent_and_policy_independent(self):
        first, second = Network(500, 1, True), Network(500, 1, True)
        lo, hi, worker, _ = first.outages[0]
        self.assertGreaterEqual(hi-lo+1, 9)
        for slot in range(lo, hi+1):
            self.assertEqual(first.slot(slot), second.slot(slot))
            self.assertIn(f'w{worker}', first.slot(slot)[2]['down_roles'])


if __name__ == '__main__':
    unittest.main()
