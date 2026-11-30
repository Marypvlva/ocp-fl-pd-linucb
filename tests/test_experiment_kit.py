"""Small deterministic software fixtures, not comparative experiments."""
import ast
import csv
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

from adaptive_planning.experiment_kit.methods import ACTIONS, ABLATIONS, REGISTRY, make_method
from adaptive_planning.experiment_kit.environment import validate_network, round_environment,apply_environment
from adaptive_planning.experiment_kit.plans import create, freeze, verify, save, jobs, HORIZONS
from adaptive_planning.experiment_kit.runner import episode_config
from adaptive_planning.finite_service.selected_controller import make_controller
from adaptive_planning.paths import ROOT


class KitControllerTests(unittest.TestCase):
    def make(self, method, **params):
        return make_method(method, 4, 2, ACTIONS, 8, 1_000_000, byte_unit=1000., rng_seed=31, **params)

    def test_every_method_interface_and_replay(self):
        for method in (*REGISTRY, *ABLATIONS):
            with self.subTest(method=method):
                a, b = self.make(method), self.make(method)
                remaining = 1_000_000
                # Identical fixed telemetry fixtures exercise serialization and
                # causal replay only; no policy reward comparison is computed.
                for selected, y in [((0, 1), 0), ((1, 3), 1), ((0, 1), 1)]:
                    ta, action = a.choose(selected, remaining)
                    tb, other = b.choose(selected, remaining)
                    self.assertEqual(action, other)
                    self.assertEqual(a.last_decision, b.last_decision)
                    json.dumps(a.last_decision, allow_nan=False)
                    cost, accepted = (200, y) if action else (0, 0)
                    for obj, token in ((a, ta), (b, tb)):
                        obj.feedback(token, accepted, cost, .1)
                        json.dumps(obj.state(), allow_nan=False)
                    remaining -= cost
                self.assertEqual(a.state(), b.state())
                self.assertEqual(sum(a.N), 6)

    def test_defer_all_methods_counts_invitations(self):
        for method in (*REGISTRY, *ABLATIONS):
            a = self.make(method)
            t, action = a.choose((0, 2), 0)
            self.assertIsNone(action)
            self.assertEqual(a.last_decision['skip_reason'], 'physical_budget_unavailable')
            a.feedback(t, 0, 0, .1)
            self.assertEqual(a.N.tolist(), [1, 0, 1, 0])
            np.testing.assert_allclose(a.Z, [.7, 0, .7, 0])

    def test_unsettled_and_censored_labels_do_not_enter_models(self):
        for method in (*REGISTRY, *ABLATIONS):
            a = self.make(method)
            initial = a.A.copy()
            token, action = a.choose((0, 1), 1_000_000)
            np.testing.assert_array_equal(a.A, initial)
            a.feedback(token, 0, 100 if action else 0, .1, censored=True)
            np.testing.assert_array_equal(a.A, initial)

    def test_delayed_baseline_updates_commit_in_order(self):
        a = self.make('cb_packing_covering')
        t, x = a.choose((0, 1), 1_000_000)
        u, y = a.choose((0, 2), 1_000_000)
        a.feedback(u, 0, 10 if y else 0, .1)
        self.assertEqual(a.committed, 0)
        a.feedback(t, 0, 10 if x else 0, .1)
        self.assertEqual(a.committed, 2)
        np.testing.assert_allclose(a.Z, [1.4, .7, .7, 0])

    def test_frozen_math_ast_unchanged(self):
        frozen = ROOT/'research/frozen_finite_service'
        manifest = json.loads((frozen/'SHA256.json').read_text())
        for name, digest in manifest.items():
            text = (frozen/name).read_text()
            self.assertEqual(sha256(text.encode()).hexdigest(), digest)
            port = (ROOT/'adaptive_planning/finite_service'/name).read_text()
            # Only dependency-loading imports and source_hashes paths may differ.
            left = [ast.dump(n) for n in ast.parse(text).body if isinstance(n, ast.ClassDef) or isinstance(n, ast.FunctionDef) and n.name != 'source_hashes']
            right = [ast.dump(n) for n in ast.parse(port).body if isinstance(n, ast.ClassDef) or isinstance(n, ast.FunctionDef) and n.name != 'source_hashes']
            self.assertEqual(left, right, name)

    def test_wrapper_preserves_frozen_decisions_and_state(self):
        wrapped = self.make('finite_service')
        raw = make_controller(4, 2, ACTIONS, 8, 1_000_000, byte_unit=1000.)
        for selected in [(0, 1), (0, 2), (0, 1)]:
            ta, action = wrapped.choose(selected, 1_000_000)
            tb, expected = raw.choose(selected, 1_000_000)
            self.assertEqual(action, expected)
            for key, value in raw.last_decision.items():
                self.assertEqual(wrapped.last_decision[key], value)
            for obj, token in ((wrapped, ta), (raw, tb)):
                obj.feedback(token, 0, 100 if action else 0, .1)
            np.testing.assert_array_equal(wrapped.A, raw.A)
            np.testing.assert_array_equal(wrapped.Z, raw.Z)

    def test_frozen_overrides_rejected(self):
        for params in (dict(alpha=.5), dict(terminal_guard=True), dict(probe_minimum=4)):
            with self.assertRaises(ValueError):
                self.make('finite_service', **params)

    def test_hidden_future_is_not_an_interface_input(self):
        for method in (*REGISTRY,*ABLATIONS):
            engine=self.make(method)
            with self.assertRaises(TypeError):
                engine.choose((0,1),1_000_000,hidden_world={'future_success':1})
            self.assertEqual(engine.steps,0)

    def test_ablation_controls(self):
        no_price = self.make('no_dual_prices')
        t, action = no_price.choose((0, 1), 1_000_000)
        no_price.feedback(t, 0, 100 if action else 0, .1)
        self.assertEqual(no_price.price, 0.)
        a = self.make('no_planned_reserve'); a.choose((0, 1), 1_000_000)
        self.assertEqual(a.last_decision['planned_credit_reserve'], 0.)
        a = self.make('no_targeted_probes'); a.choose((0, 1), 1_000_000)
        self.assertFalse(a.last_decision['targeted_feasibility_probe'])
        a = self.make('no_ucb'); a.choose((0, 1), 1_000_000)
        self.assertEqual(a.last_decision['ucb_bonus'], [0.]*4)
        a = self.make('no_service_credit'); a.choose((0, 1), 1_000_000)
        self.assertFalse(a.last_decision['service_credit_enabled'])


class PlanTests(unittest.TestCase):
    def plan(self, **kwargs):
        values = dict(methods=['finite_service'], seeds=[10, 20], blocks=2, horizon=60,
                      byte_budget=1_000_000, rho=.7, hidden=32, partition='non_iid')
        values.update(kwargs)
        return create(**values)

    def test_all_requested_horizons_and_no_automatic_execution(self):
        for h in HORIZONS:
            self.assertEqual(self.plan(horizon=h)['horizon'], h)

    def test_deterministic_independent_paired_blocks(self):
        p = self.plan(methods=['ucb1', 'finite_service'])
        self.assertEqual(jobs(p), jobs(p))
        self.assertEqual(len(jobs(p)), 8)
        seeds = {j['paired_seed'] for j in jobs(p)}
        self.assertEqual(len(seeds), 4)
        for seed in seeds:
            self.assertEqual(len([j for j in jobs(p) if j['paired_seed'] == seed]), 2)

    def test_freeze_integrity_and_mutation_rejection(self):
        with tempfile.TemporaryDirectory() as temp:
            save(Path(temp)/'plan.json', self.plan())
            digest = freeze(temp)
            self.assertEqual(len(digest), 64)
            verify(temp)
            with self.assertRaises(ValueError):
                freeze(temp)
            p = Path(temp)/'plan.json'; p.write_text(p.read_text()+' ')
            with self.assertRaises(ValueError):
                verify(temp)

    def test_ablations_not_in_core(self):
        with self.assertRaises(ValueError):
            self.plan(methods=['no_ucb'])
        self.plan(methods=['no_ucb'], suite='ablations')

    def test_episode_shared_fields(self):
        p = self.plan(methods=['ucb1', 'finite_service'])
        configs = [episode_config(p, j) for j in jobs(p)]
        for c in configs:
            self.assertEqual(c['family'], 'P')
            self.assertEqual(c['profiles'], p['profiles'])
            self.assertEqual(c['byte_budget'], p['byte_budget'])

    def test_environment_causal_draw_and_natural_rejection(self):
        network = validate_network(dict(mode='controlled', bandwidth_MBps=[1., 2.], delay_ms=[5., 10.],
            phases=[dict(start=3, context=1, bandwidth_MBps=[.5, .6])],
            outages=[dict(start=2, stop=4, roles=['w2'])]), 2)
        self.assertEqual(round_environment(network, 1, 3), round_environment(network, 1, 3))
        context, world = round_environment(network, 1, 3)
        self.assertEqual(context, 1); self.assertIn('w2', world['down_roles'])
        with self.assertRaises(ValueError):
            validate_network(dict(mode='natural', delay_ms=[1., 2.]), 2)

    def test_prolonged_outage_has_no_reopening_transient_timer(self):
        net=validate_network(dict(mode='controlled',outages=[dict(start=1,stop=3,roles=['w0'])],
            transient=dict(probability=1.,duration_s=[.1,.1],roles=['w0'])),2)
        _,world=round_environment(net,1,1)
        cluster=Mock();cluster.peers={'w0':None,'e0':None}
        apply_environment(cluster,Mock(),world)
        config=cluster.configure_roles.call_args.args[0]
        self.assertEqual(config['w0']['silent_for'],0.)
        cluster.gates.assert_called_once_with({'w0':'silent'})

    def test_raw_exports_preserve_negative_rows_and_nested_values(self):
        from adaptive_planning.experiment_kit.audit import raw_export
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/'source';dest=root/'export'
            save(source/'plan.json',self.plan());freeze(source)
            folder=source/'runs'/'fixture';folder.mkdir(parents=True)
            row=dict(accepted=0,errors=['Отказ\nwith newline'],decision=dict(skip_reason='budget'))
            (folder/'rounds.jsonl').write_text(json.dumps(row)+'\n')
            result=raw_export(source,dest)
            self.assertEqual(result['rows'],1)
            exported=json.loads((dest/'rounds.jsonl').read_text())
            self.assertEqual(exported['errors'],row['errors'])
            with (dest/'rounds.csv').open() as stream:
                csvrow=next(csv.DictReader(stream))
            self.assertEqual(csvrow['accepted'],'0')
            self.assertEqual(json.loads(csvrow['decision']),row['decision'])
            with self.assertRaises(ValueError):
                raw_export(source,source/'unsafe_export')


if __name__ == '__main__':
    unittest.main()
