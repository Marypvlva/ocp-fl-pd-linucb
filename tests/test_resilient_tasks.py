import unittest
from threading import Event, Thread

import numpy as np

from adaptive_planning.node import Gate
from adaptive_planning.resilient_tasks.channel import Channel
from adaptive_planning.resilient_tasks.planning import StateLimit, Window
from adaptive_planning.resilient_tasks.policy import ResilientScheduler, VARIANTS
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


class GateTest(unittest.TestCase):
    def test_idle_listener_yields_to_control(self):
        gate = Gate(('127.0.0.1', 0))
        stop, switched = Event(), Event()

        def listen():
            while not stop.is_set():
                gate.accept()

        def change():
            gate.set('silent')
            switched.set()

        listener = Thread(target=listen)
        command = Thread(target=change)
        listener.start()
        command.start()
        try:
            self.assertTrue(switched.wait(2.))
            self.assertEqual(gate.mode, 'silent')
        finally:
            stop.set()
            listener.join()
            command.join()
            gate.close()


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

    def test_matched_pacing_control_keeps_floor_and_episode_limit(self):
        queue = ResilientScheduler(10_000_000, self.calibration, self.setup, VARIANTS['fixed'], common_pacing=True)
        base = Choice(0, 128, None, 'base')
        extra = Choice(0, 256, None, 'extra')
        self.assertEqual(queue.cap(1, base), queue.prefix(1))
        self.assertEqual(queue.cap(1, extra), queue.prefix(1))
        self.assertEqual(queue.cap(144, base), queue.budgets['base'])
        self.assertEqual(queue.cap(144, extra), queue.budgets['extra'])

    def test_causally_identical_prefix_reproduces_adaptive_decisions(self):
        left, right = (ResilientScheduler(4_000_000, self.calibration, self.setup) for _ in range(2))
        request = Request(0, 0, 1, 15, 72, 1)
        for slot in (1, 2, 3):
            roster = ((0, 1), (0, 2), (0, 3))[slot-1]
            for queue in (left, right):
                queue.begin(slot, [request] if slot == 1 else [])
            a, b = [queue.choose(slot, 0, roster) for queue in (left, right)]
            self.assertEqual(a, b)
            for queue in (left, right):
                queue.settle_observed(a, 0, roster, False, 12_000 if a else 0, False, None, 1.8 if a else 0.)
            self.assertEqual(left.price, right.price)

    def test_impairments_are_persistent_and_policy_independent(self):
        first, second = Network(500, 1, True), Network(500, 1, True)
        lo, hi, worker, _ = first.outages[0]
        self.assertGreaterEqual(hi-lo+1, 9)
        for slot in range(lo, hi+1):
            self.assertEqual(first.slot(slot), second.slot(slot))
            self.assertIn(f'w{worker}', first.slot(slot)[2]['down_roles'])


if __name__ == '__main__':
    unittest.main()
