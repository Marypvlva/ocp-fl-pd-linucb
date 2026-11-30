"""Experimental finite-service priorities over the unchanged explicit-defer core.
No invented debt is added to Z. Planned credit reserve is recorded separately.
"""
from pathlib import Path
import importlib.util
import math
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
BASE_PATH=ROOT/'work/deeper/deferral_pd.py'
spec=importlib.util.spec_from_file_location('defer_core',BASE_PATH)
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)


class FiniteCreditPDLinUCB(base.DeferralPDLinUCB):
    def __init__(self,*args,credit_reserve=2.,terminal_urgency=False,terminal_guard=False,reliability_barrier=False,cost_filter=False,quality_mode='ucb',rng_seed=0,priority_mode='credit',**kwargs):
        if kwargs.get('time_budget') is not None:raise ValueError('FL-byte resource only')
        if not math.isfinite(credit_reserve) or credit_reserve<0:raise ValueError('Invalid planned reserve')
        super().__init__(*args,**kwargs)
        if 'defer' not in self.actions:raise ValueError('Finite-service controller requires the explicit defer action')
        if self.policy not in ('BA_PD','BA_greedy','PD'):raise ValueError('Unsupported policy for finite-service priorities')
        if quality_mode not in ('ucb','mean','ts'):raise ValueError('Invalid quality mode')
        if priority_mode not in ('credit','reflected'):raise ValueError('Invalid priority mode')
        self.priority_mode=priority_mode
        self.quality_mode=quality_mode;self.rng=np.random.default_rng(rng_seed)
        self.reliability_barrier=bool(reliability_barrier);self.cost_filter=bool(cost_filter)
        self.observed_cost_max=np.full_like(self.A,np.nan)
        self.credit_reserve=float(credit_reserve)
        self.terminal_urgency=bool(terminal_urgency);self.terminal_guard=bool(terminal_guard)

    def _learn(self,arm,index,y,cost,seconds):
        super()._learn(arm,index,y,cost,seconds)
        old=self.observed_cost_max[arm,index]
        self.observed_cost_max[arm,index]=max(cost,old) if np.isfinite(old) else cost

    def choose(self,selected,remaining_bytes,*,context=0,elapsed=0.,forced_action=None):
        index=self.feature_index(selected,context);selected=tuple(sorted(selected))
        q,c,l=self.estimates(index)
        bonus=self.alpha/np.sqrt(self.A[:,index]) if self.policy in ('BA_PD','PD') else np.zeros(len(q))
        if 'defer' in self.actions:bonus[self.actions.index('defer')]=0.
        u=np.minimum(1.,q+bonus)
        if self.quality_mode=='mean':u=q.copy()
        elif self.quality_mode=='ts':u=self.rng.beta(self.b[:,index,0],self.A[:,index]-self.b[:,index,0]);u[self.actions.index('defer')]=0.
        cost_bound=np.where(np.isfinite(self.observed_cost_max[:,index]),self.observed_cost_max[:,index],c*self.byte_unit)
        cost_bound[self.actions.index('defer')]=0.
        affordable=cost_bound<=remaining_bytes
        credit=self.served-self.rho*self.N
        future=max(0,self.horizon-self.steps-1)*self.k/self.population
        reserve=min(self.credit_reserve,self.rho*future)
        need=self.shadow_deficit() if self.priority_mode=='reflected' else np.maximum(0.,reserve-credit)
        urgency=math.sqrt(self.horizon/max(1,self.horizon-self.steps)) if self.terminal_urgency else 1.
        weight=self.V+(urgency*sum(need[list(selected)]) if self.policy!='PD' else 0.)
        scores=u-self.price*c/weight
        if self.cost_filter:scores[~affordable]=-np.inf
        a=int(np.argmax(scores));guarded=False
        if forced_action is None and self.reliability_barrier and any(credit[i]<self.rho+reserve for i in selected):
            eligible=[j for j in range(len(q)) if self.actions[j]!='defer' and (not self.cost_filter or affordable[j])]
            if eligible:a=max(eligible,key=lambda j:(u[j],-c[j]));guarded=True
        if forced_action is None and self.terminal_guard and self.horizon-self.steps<=32:
            requires=any(self.served[i]<math.ceil(self.rho*(self.N[i]+1)-1e-9) for i in selected)
            if requires:
                # Only a causal affordability estimate; the physical Ledger remains authoritative.
                eligible=[j for j in range(len(q)) if self.actions[j]!='defer' and c[j]*self.byte_unit<=remaining_bytes]
                if eligible:
                    a=max(eligible,key=lambda j:(q[j],-c[j]));guarded=True
        if forced_action is None:forced_action=self.actions[a]
        token,action=super().choose(selected,remaining_bytes,context=context,elapsed=elapsed,forced_action=forced_action)
        self.last_decision.update(service_credit=credit.tolist(),planned_credit_reserve=reserve,
            finite_priority=need.tolist(),finite_urgency=urgency,finite_weight=weight,
            finite_scores=[float(v) if np.isfinite(v) else None for v in scores],terminal_guarded=guarded,reliability_barrier=self.reliability_barrier,
            observed_cost_filter=self.cost_filter,estimated_affordable=affordable.tolist())
        return token,action
