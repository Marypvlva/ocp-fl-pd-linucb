# Experimental variant, 2026-11-30. Adds a known zero-FL-byte deferral action.
# OCP invitation and Y=0 are still counted. Original archive is unchanged.
"""Bias-aware resource control of an externally certified cohort.

The controller does not sample clients or enforce the hard byte budget. The
existing frame ledger is the latter's authority. Fixed-alpha ridge UCB is an
algorithmic exploration rule; no regret/confidence theorem is claimed here.
Only settled observations enter the regression geometry. Delayed observations
are committed in decision order and pending invitations reserve deficit debt.
"""
from itertools import combinations
import math

import numpy as np
from scipy.optimize import linprog


POLICIES = ('BA_PD', 'PD', 'BA_greedy', 'reactive', 'LP')


class DeferralPDLinUCB:
    def __init__(self, population, sample_size, actions, horizon, budget, *,
                 policy='BA_PD', rho=.7, V=4., alpha=.25, ridge=1., eta=.15,
                 byte_unit=1_000_000., time_unit=1., time_budget=None,
                 price_initial=1., contexts=1):
        if (type(population) is not int or not 2 <= population <= 16 or
                type(sample_size) is not int or not 1 <= sample_size <= population or
                type(horizon) is not int or horizon < 1 or type(budget) is not int or budget < 1):
            raise ValueError('Invalid population, cohort, horizon or byte limit')
        values=(rho,V,alpha,ridge,eta,byte_unit,time_unit,price_initial)
        if (not all(type(v) in (float,int) and math.isfinite(v) for v in values)
                or not 0 <= rho <= 1 or min(V,ridge,byte_unit,time_unit)<=0
                or min(alpha,eta,price_initial)<0 or policy not in POLICIES
                or type(contexts) is not int or contexts<1):
            raise ValueError('Invalid BA configuration')
        if time_budget is not None and (not math.isfinite(time_budget) or time_budget<=0):
            raise ValueError('Invalid expected time quota')
        self.actions=tuple(actions)
        if not self.actions or len(set(self.actions))!=len(self.actions):
            raise ValueError('Distinct action names required')
        if policy=='reactive' and 'repair' not in self.actions:raise ValueError('Reactive needs repair')
        self.population=population;self.k=sample_size;self.horizon=horizon;self.budget=budget
        self.cohorts=list(combinations(range(population),sample_size))
        if len(self.cohorts)*contexts>256:raise ValueError('Saturated context dimension exceeds 256')
        self.contexts=contexts;self.dimension=len(self.cohorts)*contexts
        self.policy=policy;self.rho=float(rho);self.V=float(V);self.alpha=float(alpha)
        self.ridge=float(ridge);self.eta=float(eta);self.byte_unit=float(byte_unit)
        self.time_unit=float(time_unit);self.time_budget=time_budget
        # Zero observed data, bounded prior means. The same prior goes to every policy.
        self.A=np.full((len(actions),self.dimension),ridge)
        self.b=np.full((len(actions),self.dimension,3),0.)
        self.b[:,:,0]=ridge*.5
        self.b[:,:,1]=ridge*1.
        self.b[:,:,2]=ridge*1.
        self.Z=np.zeros(population);self.N=np.zeros(population,dtype=np.int64)
        self.served=np.zeros(population,dtype=np.int64)
        self.price=float(price_initial);self.time_price=0.
        self.steps=0;self.committed=0;self.pending={};self.arrived={};self.bank=[]
        self.last_decision={};self.history=[]

    def feature_index(self, selected, context=0):
        selected=tuple(sorted(selected))
        if (len(selected)!=self.k or len(set(selected))!=self.k or
                selected not in self.cohorts or type(context) is not int or
                not 0<=context<self.contexts):raise ValueError('Invalid certified cohort/context')
        return self.cohorts.index(selected)*self.contexts+context

    def shadow_deficit(self):
        z=self.Z.copy()
        for item in self.pending.values():z[list(item['selected'])]+=self.rho
        return z

    def estimates(self,index):
        means=self.b[:,index,:]/self.A[:,index,None]
        q,c,l=np.clip(means[:,0],0.,1.),np.maximum(means[:,1],0.),np.maximum(means[:,2],0.)
        if 'defer' in self.actions:
            idle=self.actions.index('defer');q[idle]=c[idle]=l[idle]=0.
        return q,c,l

    def warm(self, records):
        if self.steps:raise ValueError('Calibration prior must precede decisions')
        for row in records:
            index=self.feature_index(row['selected'],row.get('context',0))
            arm=self.actions.index(row['action'])
            self._learn(arm,index,row['accepted'],row['bytes'],row['seconds'])

    def _learn(self,arm,index,y,cost,seconds):
        if y not in (0,1) or type(cost) is not int or cost<0 or not math.isfinite(seconds) or seconds<0:
            raise ValueError('Complete nonnegative feedback required')
        self.A[arm,index]+=1
        self.b[arm,index]+=np.array([y,cost/self.byte_unit,seconds/self.time_unit])

    def _lp_price(self,target):
        # Historical contexts only. No future cohorts or counterfactual labels.
        contexts=self.bank[-48:];m=len(contexts);k=len(self.actions)
        reward=[];cost=[]
        z=self.shadow_deficit()
        for index,selected in contexts:
            q,c,_=self.estimates(index)
            reward.extend((self.V+sum(z[list(selected)]))*q);cost.extend(c)
        eq=np.zeros((m,m*k))
        for j in range(m):eq[j,j*k:(j+1)*k]=1.
        fit=linprog(-np.array(reward),A_ub=np.array(cost)[None,:],b_ub=[target],
                    A_eq=eq,b_eq=np.full(m,1/m),bounds=(0,None),method='highs')
        if fit.success:return max(0.,-float(fit.ineqlin.marginals[0]))
        return self.price  # Infeasibility is recorded; never relax the hard byte guard.

    def choose(self, selected, remaining_bytes, *, context=0, elapsed=0., forced_action=None):
        if self.steps>=self.horizon:raise ValueError('Horizon exhausted')
        index=self.feature_index(selected,context)
        selected=tuple(sorted(selected))
        if type(remaining_bytes) is not int or not 0<=remaining_bytes<=self.budget:
            raise ValueError('Invalid physical remaining budget')
        if not math.isfinite(elapsed) or elapsed<0:raise ValueError('Invalid elapsed time')
        if forced_action is not None and forced_action not in self.actions:raise ValueError('Unknown forced action')
        q,c,l=self.estimates(index)
        z=self.shadow_deficit()
        weight=self.V+(sum(z[list(selected)]) if self.policy!='PD' else 0.)
        bonus=self.alpha/np.sqrt(self.A[:,index]) if self.policy in ('BA_PD','PD') else np.zeros(len(q))
        if 'defer' in self.actions:bonus[self.actions.index('defer')]=0.
        u=np.minimum(1.,q+bonus)
        target=remaining_bytes/self.byte_unit/(self.horizon-self.steps)
        time_target=(max(0.,self.time_budget-elapsed)/self.time_unit/(self.horizon-self.steps)
                     if self.time_budget is not None else 0.)
        self.bank.append((index,selected))
        price=self._lp_price(target) if self.policy=='LP' else self.price
        scores=u-(price*c+self.time_price*l)/weight
        if self.policy=='reactive':
            # Strong fixed sequential repair; its branch decisions use actual failed RPCs.
            arm=self.actions.index('repair')
        else:arm=int(np.argmax(scores))
        if forced_action is not None:arm=self.actions.index(forced_action)
        action=self.actions[arm] if remaining_bytes>0 and self.actions[arm]!='defer' else None
        self.steps+=1;token=self.steps;self.N[list(selected)]+=1
        self.pending[token]=dict(arm=arm if action else None,index=index,selected=selected,
            target=target,time_target=time_target)
        self.last_decision=dict(token=token,selected=list(selected),context=context,action=action,
            observed_mean=q.tolist(),ucb=u.tolist(),estimated_cost=c.tolist(),estimated_time=l.tolist(),
            normalized_scores=scores.tolist(),shadow_deficit=z.tolist(),weight=weight,
            byte_price=price,time_price=self.time_price,remaining_bytes=remaining_bytes,
            target_cost=target)
        return token,action

    def feedback(self,token,accepted,cost,seconds,*,censored=False):
        # Validate before mutating either the feedback buffer or any queue.
        if (type(token) is not int or token not in self.pending or token in self.arrived or
                type(accepted) not in (int,bool) or accepted not in (0,1) or
                type(cost) is not int or cost<0 or type(seconds) not in (int,float) or
                not math.isfinite(seconds) or seconds<0 or type(censored) is not bool):raise ValueError('Invalid or duplicate feedback')
        item=self.pending[token]
        if item['arm'] is None and (accepted or cost):raise ValueError('No-send cannot accept or spend')
        self.arrived[token]=(int(accepted),cost,float(seconds),censored)
        while self.committed+1 in self.arrived:
            t=self.committed+1;y,c,l,censored=self.arrived.pop(t);item=self.pending.pop(t)
            selected=list(item['selected'])
            self.Z[selected]=np.maximum(0.,self.Z[selected]+self.rho-y)
            self.served[selected]+=y
            if item['arm'] is not None and not censored:self._learn(item['arm'],item['index'],y,c,l)
            self.price=max(0.,self.price+self.eta*(c/self.byte_unit-item['target']))
            if self.time_budget is not None:
                self.time_price=max(0.,self.time_price+self.eta*(l/self.time_unit-item['time_target']))
            self.committed=t
            self.history.append(dict(token=t,accepted=y,cost=c,seconds=l,censored=censored))

    def state(self):
        return dict(invited=self.N.tolist(),served=self.served.tolist(),deficit=self.Z.tolist(),
            shadow_deficit=self.shadow_deficit().tolist(),byte_price=self.price,time_price=self.time_price,
            steps=self.steps,committed=self.committed,pending_ids=sorted(self.pending))
