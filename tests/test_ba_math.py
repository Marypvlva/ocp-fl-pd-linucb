from itertools import combinations
import unittest

import numpy as np


class EmpiricalAdmissionCertificateTests(unittest.TestCase):
    def test_queue_based_fixed_state_certificate_with_nonuniform_invitations(self):
        rng=np.random.default_rng(4729);groups=list(combinations(range(4),2));rho=.7
        for _ in range(20):
            indices=rng.integers(0,6,40);ys=rng.binomial(1,.7,40)
            N=np.zeros(4);A=N.copy();Z=N.copy();g=rng.normal(size=(4,5))
            for index,y in zip(indices,ys):
                selected=list(groups[index]);N[selected]+=1;A[selected]+=y
                Z[selected]=np.maximum(0,Z[selected]+rho-y)
            self.assertTrue(np.all(N>0));self.assertGreater(ys.sum(),0)
            v=N/80;q=A/N;m=ys.mean();mean=(v[:,None]*g).sum(axis=0)
            admitted=(v[:,None]*q[:,None]*g).sum(axis=0)/m
            self.assertAlmostEqual(float(v@q),m)
            np.testing.assert_array_less(rho-Z/N-1e-12,q)
            sigma=np.sqrt(np.sum(v*np.sum((g-mean)**2,axis=1)))
            variance=float(v@((q-m)**2));r=max(0,float(np.min(rho-Z/N)))
            first=sigma*np.sqrt(variance)/m
            certificate=sigma*np.sqrt(max(0,(1-m)*(m-r)))/m
            self.assertLessEqual(float(np.linalg.norm(admitted-mean)),first+1e-12)
            self.assertLessEqual(first,certificate+1e-12)
            G=float(np.linalg.norm(g,axis=1).max())
            population=G*np.sqrt(max(0,(1-m)*(m-r)))/m+G*np.abs(v-.25).sum()
            self.assertLessEqual(float(np.linalg.norm(admitted-g.mean(axis=0))),population+1e-12)


if __name__=='__main__':unittest.main()
