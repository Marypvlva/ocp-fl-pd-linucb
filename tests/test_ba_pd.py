import unittest
from itertools import combinations

import numpy as np

from adaptive_planning.ba_pd_linucb import BiasAwarePDLinUCB


class BAControllerTests(unittest.TestCase):
    def make(self,**kw):
        return BiasAwarePDLinUCB(4,2,('economy','repair','reserve'),8,8_000_000,**kw)

    def test_conditional_deficit_and_invites(self):
        a=self.make(rho=.7);t,_=a.choose((0,2),8_000_000)
        a.feedback(t,0,100,1.)
        np.testing.assert_allclose(a.Z,[.7,0,.7,0]);self.assertEqual(a.N.tolist(),[1,0,1,0])
        t,_=a.choose((0,1),7_999_900);a.feedback(t,1,100,1.)
        np.testing.assert_allclose(a.Z,[.4,0,.7,0])

    def test_pending_geometry_is_not_observed(self):
        a=self.make();initial=a.A.copy();t,_=a.choose((0,1),8_000_000)
        np.testing.assert_array_equal(a.A,initial)
        self.assertEqual(a.shadow_deficit().tolist(),[.7,.7,0,0])
        a.feedback(t,1,10,1.);self.assertEqual(a.A.sum(),initial.sum()+1)

    def test_out_of_order_labels_commit_in_decision_order(self):
        a=self.make();t,_=a.choose((0,1),8_000_000);u,_=a.choose((0,1),8_000_000)
        a.feedback(u,1,100,1.);self.assertEqual(a.committed,0)
        a.feedback(t,0,100,1.);self.assertEqual(a.committed,2)
        np.testing.assert_allclose(a.Z,[.4,.4,0,0])

    def test_duplicate_and_invalid_feedback_are_transactional(self):
        a=self.make();t,_=a.choose((0,1),8_000_000);a.feedback(t,0,0,0.)
        before=a.state()
        with self.assertRaises(ValueError):a.feedback(t,1,1,1.)
        self.assertEqual(before,a.state())
        t,_=a.choose((0,1),8_000_000)
        with self.assertRaises(ValueError):a.feedback(t,1,-1,1.)
        self.assertNotIn(t,a.arrived)

    def test_no_send_keeps_certified_denominator(self):
        a=self.make();t,action=a.choose((2,3),0);self.assertIsNone(action)
        a.feedback(t,0,0,.1);self.assertEqual(a.N.tolist(),[0,0,1,1])
        np.testing.assert_allclose(a.Z,[0,0,.7,.7])

    def test_budget_censoring_updates_real_debt_but_not_delivery_model(self):
        a=self.make();t,_=a.choose((0,1),8_000_000);A=a.A.copy();b=a.b.copy()
        a.feedback(t,0,400,.2,censored=True)
        np.testing.assert_array_equal(a.A,A);np.testing.assert_array_equal(a.b,b)
        np.testing.assert_allclose(a.Z,[.7,.7,0,0]);self.assertEqual(a.history[-1]['cost'],400)

    def test_invalid_cohort_is_not_resampled(self):
        a=self.make()
        for group in ((0,0),(0,4),(0,),()):
            with self.assertRaises(ValueError):a.choose(group,100)
        self.assertEqual(a.steps,0)

    def test_infeasible_service_is_not_hidden_by_clipping(self):
        a=self.make(rho=.9)
        for _ in range(8):
            t,_=a.choose((0,1),8_000_000);a.feedback(t,0,10,.1)
        np.testing.assert_allclose(a.Z,[7.2,7.2,0,0])

    def test_same_queues_for_no_exploration_control(self):
        a=self.make();b=self.make(policy='BA_greedy')
        for group,y in [((0,1),0),((0,2),1),((2,3),0)]:
            for obj in (a,b):
                t,_=obj.choose(group,8_000_000,forced_action='repair');obj.feedback(t,y,100,.1)
        np.testing.assert_array_equal(a.Z,b.Z);np.testing.assert_array_equal(a.b,b.b)

    def test_pending_debt_bound(self):
        a=self.make(rho=.8);true=np.zeros(4);groups=[(0,1),(0,2),(1,3),(0,3)]
        for group,y in zip(groups,(1,0,1,1)):
            a.choose(group,8_000_000)
            true[list(group)]=np.maximum(0,true[list(group)]+.8-y)
        delta=a.shadow_deficit()-true
        self.assertTrue(np.all(delta>=-1e-12));self.assertTrue(np.all(delta<=a.N))

    def test_calibration_is_shared_and_cannot_look_ahead(self):
        prior=[dict(selected=[0,1],action='economy',accepted=1,bytes=300,seconds=.2)]
        a=self.make();b=self.make(policy='PD');a.warm(prior);b.warm(prior)
        np.testing.assert_array_equal(a.b,b.b)
        a.choose((0,1),8_000_000)
        with self.assertRaises(ValueError):a.warm(prior)


class BiasIdentityTests(unittest.TestCase):
    def test_tv_and_bounds(self):
        rng=np.random.default_rng(614)
        for _ in range(20):
            q=rng.random(6);m=q.mean();tv=np.abs(q/m-1).mean()/2
            self.assertAlmostEqual(tv,np.abs(q-m).mean()/(2*m))
            self.assertLessEqual(tv,np.sqrt(q.var())/(2*m)+1e-12)
            self.assertLessEqual(tv,1-m+1e-12)

    def test_equal_client_marginals_do_not_imply_cohort_tv(self):
        groups=list(combinations(range(4),2));q=np.array([float(s in ((0,1),(2,3))) for s in groups])
        m=q.mean();qi=[np.mean([q[j] for j,s in enumerate(groups) if i in s]) for i in range(4)]
        np.testing.assert_allclose(qi,[1/3]*4)
        self.assertAlmostEqual(np.abs(q/m-1).mean()/2,2/3)

    def test_gradient_representation_identity_and_bound(self):
        groups=list(combinations(range(4),2));q=np.array([.2,.9,.3,.8,.1,.5]);m=q.mean()
        g=np.array([[1.,2.],[3.,-1.],[-1.,2.],[4.,7.]])
        qi=np.array([np.mean([q[j] for j,s in enumerate(groups) if i in s]) for i in range(4)])
        actual=sum(q[j]*g[list(s)].mean(axis=0) for j,s in enumerate(groups))/(6*m)
        expected=(qi[:,None]*g).mean(axis=0)/m
        np.testing.assert_allclose(actual,expected)
        bound=np.sqrt(np.mean((qi-m)**2))/m*np.sqrt(np.mean(np.sum((g-g.mean(axis=0))**2,axis=1)))
        self.assertLessEqual(np.linalg.norm(actual-g.mean(axis=0)),bound+1e-12)


if __name__=='__main__':unittest.main()
