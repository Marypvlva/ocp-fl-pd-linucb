"""Action-level feedback, completed confidence geometry and inventory accounting."""

from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/collector_v3/kit"))
from action_policy import mirror_opportunity_price, square_probabilities
from action_oful import CompletedOFUL
from model import Settings, SLA, USE, EXTRA
from policy_factory import make_policy


class ActionTests(unittest.TestCase):
    def make(self, **changes):
        s = Settings(
            mode="action_ensemble_dp", delay=2, alpha=0.02, ridge=4.0, window=4, lp_window=8
        )
        s = replace(s, **changes)
        return make_policy(s, 1, 4, 2, 16, 4, 53, np.array([[16, 16, 4, 4]]))

    def send(self, p, c=0, arm=0, value=True, cutoff=None, attempted=True):
        p.decide(c, np.array([[0, 1]]), forced_arm=arm)
        readings = np.full((1, 2, 2), 10.0 if value else -1.0)
        p.observe(
            readings,
            np.array([float(value)]),
            np.full_like(readings, attempted, bool),
            observation_horizon_ms=cutoff,
        )

    def test_dp_matches_independent_bellman_enumeration(self):
        gains = (0.0, 0.3, 0.9)

        @lru_cache(None)
        def value(n, b):
            if not n or not b:
                return 0.0
            return sum(max(value(n - 1, b), g + value(n - 1, b - 1)) for g in gains) / len(gains)

        for slots in range(2, 8):
            for b in range(1, slots):
                expected = value(slots - 1, b) - value(slots - 1, b - 1)
                self.assertAlmostEqual(mirror_opportunity_price(gains, b, slots), expected)

    def test_propensities_positive_only_on_feasible_actions(self):
        mask = np.array([True, False, True, True])
        p = square_probabilities(np.array([0.3, 9.0, 0.1, -0.8]), mask, 50.0)
        self.assertAlmostEqual(p.sum(), 1.0)
        self.assertTrue((p[mask] > 0).all())
        self.assertEqual(p[1], 0.0)

    def test_future_feedback_does_not_change_decisions_or_radii(self):
        for mode in ("action_ensemble_dp", "action_oful"):
            kw = dict(mode=mode, alpha=0.0) if mode == "action_oful" else dict(mode=mode)
            p, q = self.make(**kw), self.make(**kw)
            for _ in range(2):
                np.testing.assert_array_equal(
                    p.decide(0, np.array([[0, 1]])), q.decide(0, np.array([[0, 1]]))
                )
                self.assertEqual(p.last_decision, q.last_decision)
                p.observe(np.full((1, 2, 2), 10.0), np.array([1.0]))
                q.observe(np.full((1, 2, 2), -1.0), np.array([0.0]))
            self.assertEqual(p.delivered_rewards, 0)

    def test_no_subset_or_unchosen_action_labels(self):
        p = self.make(delay=0)
        self.send(p, arm=4)
        p.decide(0, np.array([[0, 1]]), forced_arm=0)
        self.assertGreater(p.count[0, :, 4].sum(), 0.0)
        self.assertEqual(p.count[0, :, :4].sum(), 0.0)
        self.assertEqual(p.count[0, :, 5:].sum(), 0.0)

    def test_censoring_does_not_create_long_window_or_partial_bin_trials(self):
        p = self.make(delay=0)
        self.send(p, c=0)
        p.decide(1, np.array([[0, 1]]), forced_arm=0)
        self.assertEqual(p.risk[0, 0, 0].tolist(), [1.0, 0.0, 0.0])
        self.assertEqual(p.event[0, 0, 0].tolist(), [1.0, 0.0, 0.0])
        q = self.make(delay=0)
        self.send(q, cutoff=float(SLA[0]) - 1)
        q.decide(0, np.array([[0, 1]]), forced_arm=0)
        self.assertEqual(q.risk.sum(), 0.0)

    def test_unexecuted_is_missing_survival_but_observed_zero_full_reward(self):
        p = self.make(delay=0)
        self.send(p, value=False, attempted=False)
        p.decide(0, np.array([[0, 1]]), forced_arm=0)
        self.assertEqual(p.risk.sum(), 0.0)
        self.assertEqual(p.count[0, 0, 0, 0], 1.0)
        self.assertEqual(p.win[0, 0, 0, 0], 0.0)

    def test_expired_labels_never_enter_short_history_or_refund_resources(self):
        p = self.make(delay=5, window=1)
        for i in range(8):
            self.send(p, arm=4 if i < 4 else 0)
        p.decide(0, np.array([[0, 1]]), forced_arm=0)
        self.assertGreater(p.expired_labels, 0)
        self.assertEqual(p.count[1].sum(), 0.0)
        self.assertEqual(p.spent[0], 4)
        self.assertEqual(p.gateway_spent[0, 0], 9)
        with self.assertRaises(ValueError):
            p.observe(np.zeros((1, 3, 2)), np.array([0.0]))

    def test_completed_oful_matches_explicit_ridge(self):
        p = self.make(mode="action_oful", alpha=0.0, delay=0, ridge=2.0)
        self.assertIsInstance(p, CompletedOFUL)
        context = p._id(np.array([[0, 1]]))
        x = p.feature(context, 0)
        before = p.inv.copy()
        self.send(p)
        np.testing.assert_array_equal(p.inv, before)
        p.decide(0, np.array([[0, 1]]), forced_arm=0)
        expected = np.linalg.inv(2.0 * np.eye(p.dim) + np.outer(x, x))
        np.testing.assert_allclose(p.inv[0], expected, atol=1e-12)
        np.testing.assert_allclose(p.response[0], 0.5 * x)
        self.assertEqual(p.delivered_rewards, 1)

    def test_caller_buffer_is_not_deferred_context(self):
        p, q = self.make(delay=0), self.make(delay=0)
        roster = np.array([[0, 1]])
        p.decide(0, roster, forced_arm=0)
        roster[:] = [2, 3]
        p.observe(np.full((1, 2, 2), 10.0), np.array([1.0]))
        self.send(q)
        p.decide(0, np.array([[0, 1]]), forced_arm=0)
        q.decide(0, np.array([[0, 1]]), forced_arm=0)
        np.testing.assert_array_equal(p.count, q.count)

    def test_end_to_end_caps_and_dual_recurrence(self):
        for mode in ("action_ensemble_pd", "action_ensemble_dp", "action_ensemble_lp"):
            p = self.make(mode=mode)
            previous_m, previous_g = 0, np.zeros(4, int)
            for t in range(16):
                old, gold = p.price.copy(), p.gprice.copy()
                a = int(p.decide(t % 3, np.array([[0, 1]]))[0])
                np.testing.assert_allclose(
                    p.price,
                    np.maximum(0, old + p.s.eta * (int(EXTRA[a]) - (4 - previous_m) / (16 - t))),
                )
                np.testing.assert_allclose(
                    p.gprice,
                    np.maximum(0, gold + p.s.eta * (USE[a] - (p.caps[0] - previous_g) / (16 - t))),
                )
                p.observe(np.full((1, 2, 2), 10.0), np.array([1.0]))
                previous_m, previous_g = int(p.spent[0]), p.gateway_spent[0].copy()
            self.assertLessEqual(p.spent[0], 4)
            self.assertTrue((p.gateway_spent <= p.caps).all())

    def test_invalid_dimensions_feedback_and_duplicate_observe(self):
        p = self.make()
        with self.assertRaises(ValueError):
            p.decide(0, np.array([[0, 0]]))
        self.send(p)
        with self.assertRaises(ValueError):
            p.observe(np.full((1, 2, 2), 10.0), np.array([1.0]))

    def test_live_numpy_window_index_is_accepted(self):
        p = self.make()
        p.decide(np.int64(0), np.array([[0, 1]]))

    def test_survival_cdf_is_monotone_without_spatial_independence(self):
        p = self.make(delay=0)
        self.send(p, c=2, value=False)
        p.decide(0, np.array([[0, 1]]), forced_arm=0)
        cdf = np.stack([p._survival(0, c) for c in range(3)])
        self.assertTrue((np.diff(cdf, axis=0) >= -1e-14).all())
        self.assertTrue(((cdf >= 0.0) & (cdf <= 1.0)).all())

    def test_live_loopback_and_replay_preserve_all_action_predictions(self):
        code = """
import json,sys
from pathlib import Path
import numpy as np
from distributed_live import plan,run
from program import freeze,verify_complete
from replay_program import reconstruct
root=Path.cwd(); tmp=Path(sys.argv[1]); placement=tmp/'placement.json'
placement.write_text(json.dumps(dict(workers=['local'],edges=['local']*4)))
plan(root,placement,tmp/'base','pilot',rounds=4,seeds=[81101],modes=['joint'],windows=[1000,1500,2000])
config=freeze(tmp/'base/plan.json',dict(id='action_technical_loopback',horizon=4,network_mode='natural'),
    tmp/'run','pilot',[902781],['action_ensemble_dp','action_ensemble_pd','action_ensemble_lp','action_oful'])
run(root,tmp/'run',dict(url='loopback',bind='127.0.0.1',port=0,network_mode='natural'))
for mode in config['modes']:
    episode=tmp/'run'/f'902781_{mode}'
    verify_complete(episode,config)
    rebuilt=reconstruct(tmp/'run',902781,mode)
    rows=[json.loads(p.read_text()) for p in sorted(episode.glob('round-*.json'))]
    assert len(rows)==4
    for actual,replay in zip(rows,rebuilt):
        for key in ('predictions','price_before','gateway_prices_before','mirror_spent','gateway_spent'):
            np.testing.assert_allclose(actual['policy_decision'][key],replay[key],atol=1e-12)
        assert actual['policy_decision']['path_mean_prediction'] is None
        assert actual['emulated_link_ms'] is None
"""
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(
                [sys.executable, "-c", code, tmp],
                cwd=ROOT,
                env=dict(
                    os.environ,
                    ADAPTIVE_CLOCK="wall",
                    OPENBLAS_NUM_THREADS="1",
                    OMP_NUM_THREADS="1",
                    PYTHONPATH=str(ROOT / "experiments/collector_v3/kit") + os.pathsep + str(ROOT),
                ),
                capture_output=True,
                text=True,
                timeout=240,
            )
            self.assertEqual(result.returncode, 0, result.stdout[-1000:] + result.stderr[-4000:])


if __name__ == "__main__":
    unittest.main()
