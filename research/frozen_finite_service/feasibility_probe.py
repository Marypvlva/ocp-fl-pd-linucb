"""Small paid probes when a low-credit state has no empirically feasible profile.
Probes are actual FL attempts in the model, with real invitation/cost/feedback accounting.
"""
from pathlib import Path
import importlib.util
import math
import numpy as np
p=Path(__file__).resolve().with_name('finite_credit.py')
spec=importlib.util.spec_from_file_location('finite_core_for_probe',p);base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)


def probe_action(q,c,counts,affordable,rho,minimum):
    eligible=[a for a in range(len(q)-1) if affordable[a]]
    if not eligible or max(q[a] for a in eligible)>=rho:return None
    pending=[a for a in eligible if counts[a]<minimum]
    if not pending:return None
    return min(pending,key=lambda a:(counts[a],-q[a],c[a],a))


class FeasibilityProbePDLinUCB(base.FiniteCreditPDLinUCB):
    def __init__(self,*args,probe_minimum=5,**kwargs):
        if type(probe_minimum) is not int or probe_minimum<1:raise ValueError('Invalid probe count')
        super().__init__(*args,**kwargs);self.probe_minimum=probe_minimum;self.probe_actions=0

    def choose(self,selected,remaining_bytes,*,context=0,elapsed=0.,forced_action=None):
        index=self.feature_index(selected,context);selected=tuple(sorted(selected));probe=None
        reserve=min(self.credit_reserve,self.rho*max(0,self.horizon-self.steps-1)*self.k/self.population)
        credit=self.served-self.rho*self.N
        if forced_action is None and self.reliability_barrier and any(credit[i]<self.rho+reserve for i in selected):
            q,c,_=self.estimates(index)
            bound=np.where(np.isfinite(self.observed_cost_max[:,index]),self.observed_cost_max[:,index],c*self.byte_unit);bound[-1]=0
            probe=probe_action(q,c,self.A[:,index]-self.ridge,bound<=remaining_bytes,self.rho,self.probe_minimum)
            if probe is not None:forced_action=self.actions[probe]
        token,action=super().choose(selected,remaining_bytes,context=context,elapsed=elapsed,forced_action=forced_action)
        used=bool(probe is not None and action is not None)
        self.probe_actions+=int(used);self.last_decision['targeted_feasibility_probe']=used
        return token,action
