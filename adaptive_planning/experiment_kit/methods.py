"""Causal profile controllers; all share the same certified-roster interface.

These controllers never enforce frame admission or generate OCP rosters. See
docs/EXPERIMENT_METHODS_RU.md for formulas and explicit scientific adaptations.
"""
import math
from hashlib import sha256

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from ..finite_service.deferral_pd import DeferralPDLinUCB
from ..finite_service.finite_credit import FiniteCreditPDLinUCB
from ..finite_service.feasibility_probe import FeasibilityProbePDLinUCB
from ..finite_service.selected_controller import make_controller as frozen_controller


ACTIONS = ('economy', 'repair', 'reserve', 'defer')
SOURCES = {
    'sutton': 'http://incompleteideas.net/book/the-book-2nd.html',
    'ucb1': 'https://doi.org/10.1023/A:1013689704352',
    'thompson': 'https://proceedings.mlr.press/v23/agrawal12.html',
    'linucb': 'https://arxiv.org/abs/1003.0146',
    'cbwk': 'https://proceedings.mlr.press/v49/agrawal16.html',
    'dpp': 'https://arxiv.org/abs/1008.3519',
    'mpc': 'https://sites.engineering.ucsb.edu/~jbraw/mpc/',
    'cbwlc': 'https://arxiv.org/abs/2211.07484',
    'squarecb': 'https://proceedings.mlr.press/v119/foster20a.html',
    'online_lp': 'https://arxiv.org/abs/0911.2974',
}
# The status is part of the machine-readable registry, not just prose.
REGISTRY = {
    'uniform_random': ('Uniform Random', 'static', 'definition', []),
    'round_robin': ('Round Robin', 'static', 'definition', []),
    'fixed_economy': ('Fixed Economy', 'static', 'definition', []),
    'fixed_repair': ('Fixed Repair', 'static', 'definition', []),
    'fixed_reserve': ('Fixed Reserve', 'static', 'definition', []),
    'reactive_repair': ('Reactive Repair', 'heuristic', 'local heuristic', []),
    'greedy_mean': ('Greedy Mean', 'heuristic', 'local heuristic', []),
    'greedy_ratio': ('Greedy Reward-to-Cost Ratio', 'heuristic', 'local heuristic', []),
    'ewma_adaptive': ('EWMA Adaptive', 'heuristic', 'local heuristic', []),
    'epsilon_greedy': ('epsilon-Greedy', 'bandit', 'fixed-epsilon adaptation', ['sutton']),
    'ucb1': ('UCB1', 'bandit', 'UCB1 index; known zero defer, censored labels omitted', ['ucb1']),
    'thompson': ('Thompson Sampling', 'bandit', 'Beta-Bernoulli; censored labels omitted', ['thompson']),
    'linucb': ('LinUCB', 'bandit', 'disjoint ridge with prior mean .5; clipped index', ['linucb']),
    'pd_linucb': ('Primal-Dual LinUCB', 'bandit', 'stand-specific primal-dual adaptation, not CBwK algorithm', ['linucb', 'cbwk']),
    'online_lp': ('Online LP', 'resource', 'empirical re-solving LP; not the cited online-arrival algorithm', ['online_lp']),
    'drift_plus_penalty': ('Drift-plus-Penalty', 'resource', 'estimated-outcome Lyapunov adaptation', ['dpp']),
    'rolling_horizon': ('Rolling-Horizon Resource Allocation', 'resource', 'local integer receding-horizon adaptation', ['mpc']),
    'cb_packing_covering': ('Contextual Bandits with Packing and Covering Constraints', 'resource', 'local SquareCB/Hedge adaptation; not exact Slivkins et al. algorithm or guarantee', ['cbwlc', 'squarecb']),
    'finite_service': ('Finite Service Credit + Planned Reserve + Targeted Probes + PD-LinUCB', 'author', 'frozen controller, import-only port', []),
}
ABLATIONS = ('no_ucb', 'no_service_credit', 'no_planned_reserve', 'no_targeted_probes', 'no_dual_prices')
FROZEN = dict(V=4., alpha=.25, ridge=1., eta=.15, price_initial=1.)


def registry():
    return [dict(id=k, name=v[0], category=v[1], implementation=v[2],
                 sources=[SOURCES[s] for s in v[3]]) for k, v in REGISTRY.items()]


class Baseline(DeferralPDLinUCB):
    """Global noncontextual statistics plus saturated causal contextual models.

    Every observation is committed through the inherited ordered-feedback path.
    Incomplete budget-censored attempts update accounting, not complete labels.
    """
    def __init__(self, *args, method, rng_seed=0, epsilon=.1, ewma_beta=.2,
                 lookahead=12, lp_window=48, squarecb_gamma=10., dual_eta=.1,
                 dual_scale=1., **kwargs):
        super().__init__(*args, policy='PD', **kwargs)
        if (not 0 <= epsilon <= 1 or not 0 < ewma_beta <= 1 or
                type(lookahead) is not int or lookahead < 1 or
                type(lp_window) is not int or lp_window < 1 or
                not math.isfinite(squarecb_gamma) or squarecb_gamma <= 0 or
                not math.isfinite(dual_eta) or dual_eta < 0 or
                not math.isfinite(dual_scale) or dual_scale < 0):
            raise ValueError('Invalid baseline parameters')
        self.method = method
        self.rng = np.random.default_rng(rng_seed)
        self.epsilon, self.ewma_beta = epsilon, ewma_beta
        self.lookahead, self.lp_window = lookahead, lp_window
        self.squarecb_gamma, self.dual_eta, self.dual_scale = squarecb_gamma, dual_eta, dual_scale
        self.count = np.zeros(len(self.actions))
        self.success = np.zeros(len(self.actions))
        self.cost_sum = np.zeros(len(self.actions))
        self.ewma_q = np.full(len(self.actions), .5)
        self.ewma_c = np.ones(len(self.actions))
        self.last_y = 1
        self.resource_queue = 0.
        self.hedge_log = np.zeros(self.population + 2)  # byte, per-client covering, dummy

    def _learn(self, arm, index, y, cost, seconds):
        super()._learn(arm, index, y, cost, seconds)
        self.count[arm] += 1
        self.success[arm] += y
        self.cost_sum[arm] += cost / self.byte_unit
        beta = self.ewma_beta
        self.ewma_q[arm] = (1-beta)*self.ewma_q[arm] + beta*y
        self.ewma_c[arm] = (1-beta)*self.ewma_c[arm] + beta*cost/self.byte_unit

    def _means(self):
        q = (.5*self.ridge+self.success)/(self.ridge+self.count)
        c = (self.ridge+self.cost_sum)/(self.ridge+self.count)
        q[-1] = c[-1] = 0.
        return q, c

    def _lp(self, index, target):
        # Empirical distribution of already observed contexts, including current x.
        contexts = [i for i, _ in self.bank[-self.lp_window:]] + [index]
        indices, counts = np.unique(contexts, return_counts=True)
        mass = counts/counts.sum()
        q, c = zip(*(self.estimates(int(i))[:2] for i in indices))
        q, c = np.array(q), np.array(c)
        n, k = q.shape
        eq = np.zeros((n, n*k))
        for j in range(n):
            eq[j, j*k:(j+1)*k] = 1.
        fit = linprog(-(mass[:, None]*q).ravel(),
                      A_ub=(mass[:, None]*c).reshape(1, -1), b_ub=[target],
                      A_eq=eq, b_eq=np.ones(n), bounds=(0, 1), method='highs')
        if fit.success:
            p = np.maximum(0., fit.x.reshape(n, k)[list(indices).index(index)])
            return p/p.sum(), dict(solver='linprog-highs', success=True,
                                  byte_shadow_price=max(0., -float(fit.ineqlin.marginals[0])))
        return np.eye(1, len(self.actions), len(self.actions)-1)[0], dict(
            solver='linprog-highs', success=False, message=fit.message)

    def _rolling(self, q, c, target):
        h = min(self.lookahead, self.horizon-self.steps)
        # Current known context held constant, no future roster prediction.
        fit = milp(-q, integrality=np.ones(len(q)), bounds=Bounds(0, h),
                   constraints=[LinearConstraint(np.ones((1, len(q))), h, h),
                                LinearConstraint(c[None, :], -np.inf, h*target)],
                   options={'mip_rel_gap': 0.})
        if fit.success and fit.x is not None:
            counts = np.maximum(0, np.rint(fit.x))
            if counts.sum() == h and float(counts@c) <= h*target+1e-7:
                return counts/h, dict(solver='milp-highs', success=True, counts=counts.tolist(), lookahead=h)
        return np.eye(1, len(q), len(q)-1)[0], dict(solver='milp-highs', success=False, lookahead=h)

    def choose(self, selected, remaining_bytes, *, context=0, elapsed=0., forced_action=None):
        index = self.feature_index(selected, context)
        if type(remaining_bytes) is not int or not 0 <= remaining_bytes <= self.budget:
            raise ValueError('Invalid physical remaining budget')
        if self.steps >= self.horizon:
            raise ValueError('Horizon exhausted')
        q, c, _ = self.estimates(index)
        gq, gc = self._means()
        bonus = np.zeros(len(q))
        probabilities = None
        solver = None
        target = remaining_bytes/self.byte_unit/(self.horizon-self.steps)
        scores = gq.copy()
        method = self.method
        if method == 'uniform_random':
            probabilities = np.full(len(q), 1/len(q))
        elif method == 'round_robin':
            scores[:] = 0.; scores[self.steps % len(q)] = 1.
        elif method.startswith('fixed_'):
            scores[:] = 0.; scores[self.actions.index(method[6:])] = 1.
        elif method == 'reactive_repair':
            scores[:] = 0.; scores[self.actions.index('repair' if self.last_y == 0 else 'economy')] = 1.
        elif method == 'greedy_ratio':
            scores = gq/np.maximum(gc, 1e-12)
        elif method == 'ewma_adaptive':
            scores = self.ewma_q/np.maximum(self.ewma_c, 1e-12); scores[-1] = 0.
        elif method == 'epsilon_greedy':
            probabilities = np.full(len(q), self.epsilon/len(q))
            probabilities[int(np.argmax(gq))] += 1-self.epsilon
        elif method == 'ucb1':
            q = np.divide(self.success, self.count, out=np.full(len(q),.5), where=self.count > 0);q[-1]=0.
            untried = np.flatnonzero(self.count[:-1] == 0)
            if len(untried):
                scores[:] = 0.; scores[untried[0]] = 1.
            else:
                q = np.divide(self.success, self.count, out=np.zeros(len(q)), where=self.count > 0)
                bonus[:-1] = np.sqrt(2*math.log(max(1., self.count.sum()))/self.count[:-1])
                scores = q+bonus
        elif method == 'thompson':
            scores = self.rng.beta(1+self.success, 1+self.count-self.success); scores[-1] = 0.
            gq=(1+self.success)/(2+self.count);gq[-1]=0.
        elif method in ('linucb', 'pd_linucb'):
            bonus = self.alpha/np.sqrt(self.A[:, index]); bonus[-1] = 0.
            scores = np.minimum(1., q+bonus)
            if method == 'pd_linucb':
                scores -= self.price*c/self.V
        elif method == 'online_lp':
            probabilities, solver = self._lp(index, target)
        elif method == 'rolling_horizon':
            probabilities, solver = self._rolling(q, c, target)
        elif method == 'drift_plus_penalty':
            scores = (self.V+sum(self.shadow_deficit()[list(selected)]))*q-self.resource_queue*c
        elif method == 'cb_packing_covering':
            weights = np.exp(self.hedge_log-np.max(self.hedge_log)); weights /= weights.sum()
            violations = np.zeros((len(q), self.population+2))
            violations[:, 0] = np.minimum(1., c*self.byte_unit/self.budget)-1/self.horizon
            for i in selected:
                violations[:, 1+i] = self.rho-q
            # Lagrangian prediction mapped to [0,1] for SquareCB probabilities.
            scores = (q-self.dual_scale*(violations@weights)+self.dual_scale)/(1+2*self.dual_scale)
            best = int(np.argmax(scores))
            probabilities = 1/(len(q)+self.squarecb_gamma*(scores[best]-scores))
            probabilities[best] = 0.
            probabilities[best] = 1-probabilities.sum()
        elif method != 'greedy_mean':
            raise ValueError('Unknown baseline')
        if forced_action is None:
            arm = int(self.rng.choice(len(q), p=probabilities)) if probabilities is not None else int(np.argmax(scores))
            forced_action = self.actions[arm]
        token, action = super().choose(selected, remaining_bytes, context=context, elapsed=elapsed, forced_action=forced_action)
        logged_q=q if method in (
            'linucb', 'pd_linucb', 'online_lp', 'rolling_horizon', 'drift_plus_penalty', 'cb_packing_covering', 'ucb1') else gq
        if method=='ewma_adaptive':logged_q=self.ewma_q.copy();logged_q[-1]=0.
        logged_c=c if method in ('linucb','pd_linucb','online_lp','rolling_horizon','drift_plus_penalty','cb_packing_covering') else gc
        if method=='ewma_adaptive':logged_c=self.ewma_c.copy();logged_c[-1]=0.
        self.last_decision.update(method=method, observed_mean=logged_q.tolist(), ucb=(logged_q+bonus).tolist(),
            estimated_cost=logged_c.tolist(),
            ucb_bonus=bonus.tolist(), method_scores=scores.tolist(),
            sampling_probabilities=probabilities.tolist() if probabilities is not None else None,
            global_count=self.count.tolist(), global_mean=gq.tolist(), global_cost=gc.tolist(),
            solver=solver, resource_queue=self.resource_queue,
            covering_duals=(np.exp(self.hedge_log-np.max(self.hedge_log))/np.exp(self.hedge_log-np.max(self.hedge_log)).sum()).tolist()
            if method == 'cb_packing_covering' else None)
        return token, action

    def feedback(self, token, accepted, cost, seconds, *, censored=False):
        previous = self.committed
        pending = dict(self.pending)
        super().feedback(token, accepted, cost, seconds, censored=censored)
        for row in self.history:
            if previous < row['token'] <= self.committed:
                item = pending[row['token']]
                self.last_y = row['accepted']
                self.resource_queue = max(0., self.resource_queue+row['cost']/self.byte_unit-item['target'])
                if self.method == 'cb_packing_covering':
                    v = np.zeros(self.population+2)
                    v[0] = row['cost']/self.budget-1/self.horizon
                    v[1+np.array(item['selected'])] = self.rho-row['accepted']
                    self.hedge_log += self.dual_eta*v
                    self.hedge_log -= np.max(self.hedge_log)

    def state(self):
        return dict(super().state(), method=self.method, global_count=self.count.tolist(),
                    global_success=self.success.tolist(), resource_queue=self.resource_queue,
                    hedge_log=self.hedge_log.tolist(), rng_state=self.rng.bit_generator.state)


class Controller:
    """Common logging envelope; frozen decisions and feedback remain untouched."""
    def __init__(self, engine, method):
        self.engine, self.method = engine, method
        self.last_decision = {}

    def __getattr__(self, name):
        return getattr(self.engine, name)

    def choose(self, selected, remaining_bytes, **kwargs):
        before_credit = self.engine.served-self.engine.rho*self.engine.N
        token, action = self.engine.choose(selected, remaining_bytes, **kwargs)
        d = dict(self.engine.last_decision)
        index = self.engine.feature_index(selected, kwargs.get('context', 0))
        x = [int(j == index) for j in range(self.engine.dimension)]
        q = d['observed_mean']
        bonus = d.get('ucb_bonus', [max(0., u-p) for u, p in zip(d['ucb'], q)])
        if self.method == 'no_ucb':
            bonus = [0.]*len(q)
            d['ucb']=list(q)
        d.update(method=self.method, feature_index=index, context_features=x,
                 action_catalog=list(ACTIONS), available_actions=list(ACTIONS) if remaining_bytes else ['defer'],
                 ucb_bonus=bonus, service_credit=before_credit.tolist(),
                 virtual_queues=self.engine.Z.tolist(), planned_credit_reserve=d.get('planned_credit_reserve'),
                 targeted_feasibility_probe=d.get('targeted_feasibility_probe', False),
                 service_credit_enabled=self.method not in ('no_service_credit',) and self.method in ('finite_service', *ABLATIONS),
                 skip_reason=('physical_budget_unavailable' if remaining_bytes == 0 else 'controller_defer') if action is None else None)
        self.last_decision = d
        return token, action

    def feedback(self, *args, **kwargs):
        return self.engine.feedback(*args, **kwargs)

    def state(self):
        learned=[self.engine.A,self.engine.b]
        for name in ('observed_cost_max','ewma_q','ewma_c','cost_sum'):
            value=getattr(self.engine,name,None)
            if value is not None:learned.append(value)
        digest=sha256(b''.join(np.asarray(a,dtype='<f8').tobytes() for a in learned)).hexdigest()
        return dict(self.engine.state(), method=self.method,learner_sha256=digest,
                    service_credit=(self.engine.served-self.engine.rho*self.engine.N).tolist())


def make_method(method, population, sample_size, actions, horizon, budget, *, rng_seed=0, **params):
    if tuple(actions) != ACTIONS:
        raise ValueError('All kit methods require the shared economy/repair/reserve/defer catalog')
    if method not in REGISTRY and method not in ABLATIONS:
        raise ValueError('Unknown method: '+method)
    args = (population, sample_size, actions, horizon, budget)
    if method == 'finite_service' or method in ABLATIONS:
        allowed = set(FROZEN)|{'rho', 'contexts', 'byte_unit'}
        if set(params)-allowed:
            raise ValueError('Unsupported override of frozen controller: '+str(sorted(set(params)-allowed)))
        for key, value in FROZEN.items():
            if key in params and params[key] != value:
                raise ValueError(key+' differs from the frozen author controller')
            params[key] = value
        if method == 'finite_service':
            engine = frozen_controller(*args, **params)
        else:
            options = dict(credit_reserve=2., reliability_barrier=True, cost_filter=True, quality_mode='ucb')
            if method == 'no_ucb':
                options['quality_mode'] = 'mean'
            if method == 'no_planned_reserve':
                options['credit_reserve'] = 0.
            if method == 'no_dual_prices':
                params.update(price_initial=0., eta=0.)
            if method == 'no_service_credit':
                # Remove all credit-driven priorities, including their dependent
                # reserve/barrier/probe triggers. Real quotas remain in accounting.
                engine = DeferralPDLinUCB(*args, policy='PD', **params)
            elif method == 'no_targeted_probes':
                engine = FiniteCreditPDLinUCB(*args, **options, **params)
            else:
                engine = FeasibilityProbePDLinUCB(*args, probe_minimum=3, **options, **params)
    else:
        engine = Baseline(*args, method=method, rng_seed=rng_seed, **params)
    return Controller(engine, method)
