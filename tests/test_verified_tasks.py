import json
import unittest
from types import SimpleNamespace

from adaptive_planning.verified_tasks.__main__ import DATA
from adaptive_planning.verified_tasks.policy import Choice, Scheduler
from adaptive_planning.verified_tasks.windows import Projection, best_action
from adaptive_planning.verified_tasks.workload import Request


class VerifiedTaskTests(unittest.TestCase):
    def test_exact_continuation_can_prioritize_opening_the_urgent_job(self):
        late = SimpleNamespace(job=SimpleNamespace(id=0, deadline=23), receipts={128: {(2, 3)}})
        urgent = SimpleNamespace(job=SimpleNamespace(id=1, deadline=11), receipts={})
        actions = [Choice(0, 128, (2, 3), 'base'), Choice(1, 128, None, 'base')]
        horizon = Projection(10, (0, 1), [late, urgent], [3]*13, 128)
        expectation, _ = horizon.exact(actions)
        self.assertAlmostEqual(expectation[0], 1.)
        self.assertAlmostEqual(expectation[1], 1-(5/6)**13+1/6)
        self.assertEqual(best_action(actions, expectation, actions[0]), actions[1])

    def test_release_and_nonoverlapping_completion_are_checked(self):
        calibration = json.loads((DATA/'calibration.json').read_text())
        setup = json.loads((DATA/'setup.json').read_text())
        scheduler = Scheduler(6_000_000, calibration, setup)
        job = Request(0, 0, 1, 16, 72, 0)
        with self.assertRaises(ValueError):
            scheduler.choose(1, 0, (0, 1))
        scheduler.begin(1, [job])
        first = scheduler.choose(1, 0, (0, 1))
        self.assertEqual(first, Choice(0, 128, None, 'base'))
        with self.assertRaises(ValueError):
            scheduler.settle(first, 0, (0, 1), True, 6_000_000, False, None)
        scheduler.settle(first, 0, (0, 1), True, 73_000, False, None)
        scheduler.begin(2, [])
        with self.assertRaises(ValueError):
            scheduler.settle(Choice(0, 128, (0, 1), 'base'), 0, (0, 2), True, 73_000, False, .4)
        last = scheduler.choose(2, 0, (2, 3))
        self.assertEqual(last, Choice(0, 128, (0, 1), 'base'))
        scheduler.settle(last, 0, (2, 3), True, 74_000, False, .4)
        self.assertEqual(scheduler.jobs[0].best_width, 128)
        self.assertEqual(scheduler.spent['base'], 147_000)
        with self.assertRaises(ValueError):
            scheduler.settle(last, 0, (2, 3), True, 74_000, False, .4)


if __name__ == '__main__':
    unittest.main()
