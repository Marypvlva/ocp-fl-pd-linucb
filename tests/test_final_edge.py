from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from adaptive_planning.final_edge.policies import Competitor, FAMILIES, make_policy
from adaptive_planning.final_edge.scenario import HORIZON, Network, Reservoir, blocks
from adaptive_planning.final_edge.study import models
from adaptive_planning.resilient_tasks.runner import settle
from adaptive_planning.resilient_tasks.scenario import Outcome
from adaptive_planning.tcp_transport import ProtocolError
from adaptive_planning.verified_tasks.decks import DeckAuthority, canonical_hash
from adaptive_planning.verified_tasks.workload import Request
from experiments.final_edge.fedqueue import METHOD, factory
from experiments.final_edge.lean import METHOD as LEAN, factory as lean_factory
from experiments.final_edge.run import job


class ModelsTest(unittest.TestCase):
    def setUp(self):
        self.calibration, self.setup = models([])

    def test_quota_resolving_convex_breakpoint(self):
        demand = [[(0., 0.), (1., 2.)], [(0., 0.), (1., 3.)]]
        self.assertAlmostEqual(Competitor.resolve_price(demand, 1.25), 1/3, places=6)
        self.assertAlmostEqual(Competitor.resolve_price(demand, 0), .5)

    def test_dispatch_family_preserves_causal_queue_and_episode_ceiling(self):
        for method in (*FAMILIES, METHOD, LEAN):
            with self.subTest(method=method):
                build = {METHOD: factory, LEAN: lean_factory}.get(method, make_policy)
                controller = build(1_900_000, self.calibration, self.setup, method, 0)
                for t in range(1, HORIZON+1):
                    arrivals = [Request(0, 0, 1, 16, 128, 5)] if t == 1 else []
                    controller.begin(t, arrivals)
                    action = controller.choose(t, 0, (0, 1))
                    cap = controller.cap(t, action)
                    self.assertLessEqual(cap, 1_900_000)
                    if action:
                        self.assertEqual(action.job, 0)
                        self.assertLess(t, 16)
                    cost = min(25_000, cap-sum(controller.spent.values())) if action else 0
                    settle(controller, action, 0, (0, 1), Outcome(False, cost, .7), False, None)
                    self.assertEqual(controller.horizon, HORIZON)

    def test_switch_chooses_exact_small_terminal_window(self):
        controller = make_policy(3_000_000, self.calibration, self.setup, 'switch', 0)
        controller.begin(1, [Request(0, 0, 1, 3, 128, 5)])
        controller.choose(1, 0, (0, 1))
        self.assertEqual(controller.mode_counts['exact'], 1)

    def test_signed_deck_horizon_requires_matching_length(self):
        with TemporaryDirectory() as path:
            p = Path(path)/'deck.json'
            p.write_text(f'{{"chain":{{}}, "tickets":[], "tickets_sha256":"{canonical_hash([])}"}}')
            with self.assertRaisesRegex(ValueError, 'length'):
                DeckAuthority(p, horizon=3)

    def test_transport_restarts_only_for_management_failure(self):
        with TemporaryDirectory() as path:
            args = ('tcp_validation', {'seed': 7}, None, Path(path), [], [], 'test')
            with patch('experiments.final_edge.run.paired_tcp',
                       side_effect=[ProtocolError('Role e0 failed to start'), []]) as attempt:
                self.assertEqual(job(args), [])
                self.assertEqual(attempt.call_count, 2)
            with patch('experiments.final_edge.run.paired_tcp',
                       side_effect=ProtocolError('Receipt verification failed')) as attempt:
                with self.assertRaisesRegex(ProtocolError, 'Receipt verification'):
                    job(args)
                self.assertEqual(attempt.call_count, 1)


class WorkloadTest(unittest.TestCase):
    def test_disjoint_trace_families(self):
        a,b = list(blocks(994101,2)), list(blocks(994201,4,(4,8,12)))
        self.assertEqual((len(a),len(b)), (12,72))
        self.assertTrue({c['seed'] for c in a}.isdisjoint(c['seed'] for c in b))

    def test_exogenous_outages_remain_persistent(self):
        a, b = [Network(994101, 'bursty') for _ in range(2)]
        lo, hi, worker, _ = a.outages[0]
        for t in range(lo, hi+1):
            self.assertEqual(a.slot(t), b.slot(t))
            self.assertIn(f'w{worker}', a.slot(t)[2]['down_roles'])

    def test_reservoir_reuses_measured_joint_outcomes(self):
        rng=np.random.default_rng(42)
        rows=[dict(censored=False,context=0,width=128,exposure=2,accepted=False,bytes=4000,elapsed_s=1.6)]*6
        rows.extend([dict(censored=False,context=0,width=128,exposure=0,accepted=True,
                          bytes=64000,elapsed_s=.8)]*6)
        reservoir = Reservoir(rows)
        self.assertEqual(reservoir.sample(0,128,2,rng.random()),Outcome(False,4000,1.6))
        self.assertEqual(reservoir.sample(0,128,0,rng.random()),Outcome(True,64000,.8))


if __name__ == '__main__':
    unittest.main()
