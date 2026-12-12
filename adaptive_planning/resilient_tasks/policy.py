"""One byte ledger, a protected forecast reserve, and causal action ranking."""

from dataclasses import dataclass, replace
from math import ceil, sqrt

import numpy as np

from ..verified_tasks.estimates import BASE_WIDTH, OUTCOME_UNIT, UPGRADE
from ..verified_tasks.policy import Choice, Scheduler
from ..verified_tasks.windows import PAIR_ID, PAIRS
from .channel import UNIT, Channel
from .planning import StateLimit, Window


@dataclass(frozen=True)
class Configuration:
    reserve: bool = True
    reliability: bool = True
    adaptive: bool = True
    bonus: float = .12
    dual: bool = True
    arrivals: bool = True
    skip: bool = True
    joint: bool = True
    tail_gate: bool = True
    samples: int = 24
    span: int = 4
    reserve_multiplier: float = .55
    dual_step: float = .68


FULL = Configuration()
VARIANTS = {
    'full': FULL,
    'fixed': replace(FULL, reserve=False),
    'certain': replace(FULL, reliability=False),
    'frozen': replace(FULL, adaptive=False),
    'no_bonus': replace(FULL, bonus=0.),
    'no_dual': replace(FULL, dual=False),
    'no_arrivals': replace(FULL, arrivals=False),
    'no_skip': replace(FULL, skip=False),
    'independent': replace(FULL, joint=False),
    'mean_gate': replace(FULL, tail_gate=False),
    'exact_window': replace(FULL, samples=0),
}


class ArrivalForecast:
    def __init__(self):
        self.mass, self.events, self.burst, self.life = 10., 2., 2., 32.

    def observe(self, arrivals):
        self.mass = .965*self.mass+1
        self.events = .965*self.events+bool(arrivals)
        self.burst = .965*self.burst+len(arrivals)
        self.life = .965*self.life+sum(a.deadline-a.start for a in arrivals)

    @property
    def rate(self):
        return min(.70, self.burst/self.mass)

    @property
    def probability(self):
        return min(.70, self.events/self.mass)

    @property
    def lifetime(self):
        return max(2, round(self.life/self.burst))


class ResilientScheduler(Scheduler):
    def __init__(self, budget, calibration, setup, config=FULL, *, lag=True, heterogeneous=True,
                 split_bills=True, common_pacing=False):
        super().__init__(budget, calibration, setup)
        self.config = config
        self.budget = budget
        self.prefix_burst = round(max(self.quote.values())*setup.get('burst_scale', 1.))
        self.reserve = 0
        self.forecast = ArrivalForecast()
        self.model = Channel(calibration, config.adaptive, config.bonus, lag=lag, heterogeneous=heterogeneous)
        self.split_bills = split_bills
        self.common_pacing = common_pacing
        self.price = .12 if config.dual else 0.
        self.exact_states = self.fallbacks = self.blocked_extras = 0
        self.reserve_sum = self.skipped_with_offer = 0

    @property
    def charged(self):
        return sum(self.spent.values())

    def prefix(self, slot):
        return min(self.budget, self.budget*slot//self.horizon+self.prefix_burst)

    def cap(self, slot, choice):
        common = self.prefix(slot)
        if not self.config.reserve:
            if self.common_pacing:
                if choice is None:
                    return common
                remaining = self.budgets[choice.fund]-self.spent[choice.fund]
                return min(common, self.charged+remaining)
            return min(common, super().cap(slot, choice))
        if choice and choice.fund == 'extra':
            return max(self.charged, min(common, self.budget-self.reserve))
        return common

    def begin(self, slot, arrivals):
        super().begin(slot, arrivals)
        self.forecast.observe(arrivals)

    def upcoming(self, width):
        quotes = self.model.estimates(width)
        weights = self.model.counts/self.model.counts.sum()
        result = []
        for i in range(len(PAIRS)):
            rows = quotes[i::6]
            success = sum(w*q.success for w, q in zip(weights, rows))
            good = sum(w*q.success*q.accepted for w, q in zip(weights, rows))/success
            bad = sum(w*(1-q.success)*q.rejected for w, q in zip(weights, rows))/(1-success)
            if not self.split_bills:
                good = bad = success*good+(1-success)*bad
            result.append((success if self.config.reliability else 1., good, bad))
        return result

    @staticmethod
    def need(left, mask, upcoming):
        if left <= 0:
            return 0., 0.
        if mask == 0:
            p = sum(r[0] for r in upcoming)/6
            mean = sum(q*a+(1-q)*b for q, a, b in upcoming)/6
            first = (1-(1-p)**max(0, left-1))/p*mean
            # Integrate the first successful receipt time, then its complement.
            second = 0.
            for roster, (first_p, _, _) in enumerate(upcoming):
                q, a, b = upcoming[5-roster]
                bill = (q*a+(1-q)*b)/q
                second += sum((1-p)**t*first_p/6*(1-(1-q/6)**(left-t-1))*bill
                              for t in range(left-1))
            amount = first+second
        else:
            relevant = [row for i, row in enumerate(upcoming) if mask & (1 << (5-i))]
            p = sum(r[0] for r in relevant)/6
            mean = sum(q*a+(1-q)*b for q, a, b in relevant)/6
            amount = (1-(1-p)**left)*mean/p
        return amount, amount*max(max(a, b) for _, a, b in upcoming)

    def protected(self, active, upcoming):
        remaining = self.budget-self.charged
        sums, variance = 0., 0.
        for state, mask in active:
            demand, proxy = self.need(state.job.deadline-self.slot+1, mask, upcoming)
            sums += demand
            variance += proxy
        if self.config.arrivals:
            opportunities = max(0, self.last_release-self.slot)
            lifetime = self.forecast.lifetime
            # At the episode boundary an arrival may have a shorter window.
            far = max(0, min(opportunities, self.horizon-lifetime-self.slot))
            sizes = [(lifetime+1, far)]+[(self.horizon-self.slot-d+1, 1)
                                         for d in range(far+1, opportunities+1)]
            for left, multiplicity in sizes:
                if not multiplicity:
                    continue
                count = multiplicity*self.forecast.rate
                demand, proxy = self.need(left, 0, upcoming)
                sums += count*demand
                variance += count*(proxy+demand**2)
        return min(remaining, ceil(sums+self.config.reserve_multiplier*sqrt(variance)))

    def gate(self, quote):
        return quote.gate if self.config.tail_gate else ceil(quote.expected)

    def choose(self, slot, context, roster):
        self.model.begin(context)
        index = PAIR_ID[roster]
        current = self.model.estimates(BASE_WIDTH)[6*context+index]
        upcoming = self.upcoming(BASE_WIDTH)
        active = self.active()
        todo = [(s, sum(1 << PAIR_ID[r] for r in s.receipts.get(BASE_WIDTH, ())))
                for s in active if BASE_WIDTH not in s.complete]
        todo.sort(key=lambda row: (row[0].job.deadline, row[1], row[0].job.id))
        self.reserve = self.protected(todo, upcoming) if self.config.reserve else 0
        self.reserve_sum += self.reserve
        jobs = tuple((s.job.deadline-slot, mask) for s, mask in todo)
        actions, root = [], []
        for j, (s, mask) in enumerate(todo):
            mate = self.complement(roster, s.receipts.get(BASE_WIDTH, ()))
            if mask & (1 << index) or (mate is None and s.job.deadline == slot):
                continue
            choice = Choice(s.job.id, BASE_WIDTH, mate, 'base')
            if self.cap(slot, choice)-self.charged < self.gate(current):
                continue
            q = current.upper_success if self.config.reliability else 1.
            bills = current.bins() if self.split_bills else (ceil(current.expected/UNIT),)*2
            root.append((j, index, mate is not None, q, *bills))
            actions.append(choice)

        if root:
            gains = self.base_gains(slot, context, jobs, upcoming, root)
        else:
            gains = []
        extras = self.refinements(slot, context, roster, active)
        candidates = list(zip(gains, actions, strict=True))+extras
        if not candidates:
            return None
        score, action = max(candidates, key=lambda a: (a[0], a[1].finish, -self.jobs[a[1].job].job.deadline, -a[1].job))
        if score <= 1e-10 and (self.config.skip or not actions):
            self.skipped_with_offer += 1
            return None
        return action

    def planning_size(self, slot, jobs, upcoming):
        return min(self.config.span, self.horizon-slot), self.config.samples

    @staticmethod
    def window_values(window, jobs, root, draws, samples):
        paths = window.draw(draws, samples) if samples else None
        return window.evaluate(jobs, [None, *root], paths)

    def base_gains(self, slot, context, jobs, upcoming, root):
        span, samples = self.planning_size(slot, jobs, upcoming)
        remaining = ((self.budget-self.charged) if self.config.reserve else
                     (self.budgets['base']-self.spent['base']))
        if self.config.reserve:
            unissued = tuple(ceil((self.budget-self.prefix(t))/UNIT) for t in range(slot+1, slot+span+1))
        elif self.common_pacing:
            unissued = tuple(ceil(max(0, remaining-(self.prefix(t)-self.charged))/UNIT)
                             for t in range(slot+1, slot+span+1))
        else:
            unissued = tuple(ceil((self.budgets['base']-self.allowance('base', t))/UNIT)
                             for t in range(slot+1, slot+span+1))
        p = self.forecast.probability if self.config.arrivals else 0.
        arrivals = np.array([p if slot+t <= self.last_release else 0. for t in range(1, span+1)])
        table = [(q, ceil(a/UNIT), ceil(b/UNIT)) for q, a, b in upcoming]
        price = self.price*UNIT/OUTCOME_UNIT
        args = (table, (arrivals, self.forecast.lifetime), span, remaining//UNIT)
        draws = np.random.default_rng([21937, slot, context])
        window = Window(*args, price, unissued, self.horizon-slot)
        if not self.config.joint:
            paths = window.draw(draws, samples) if samples else None
            values = []
            for root_action in root:
                j, *rest = root_action
                alone = window.evaluate((jobs[j],), (None, (0, *rest)), paths)
                values.append(alone[1]-alone[0])
            return values
        try:
            values = self.window_values(window, jobs, root, draws, samples)
        except StateLimit:
            self.fallbacks += 1
            values = window.evaluate(jobs, [None, *root], window.draw(draws, FULL.samples))
        self.exact_states += window.states
        return [v-values[0] for v in values[1:]]

    def refinements(self, slot, context, roster, states):
        elements = []
        index = PAIR_ID[roster]
        for state in states:
            if BASE_WIDTH not in state.complete:
                continue
            for width in UPGRADE:
                if width in state.complete:
                    continue
                parts = state.receipts.get(width, set())
                mate = self.complement(roster, parts)
                if mate is None and (parts or state.job.deadline == slot):
                    continue
                chosen = Choice(state.job.id, width, mate, 'extra')
                q = self.model.estimates(width)[6*context+index]
                room = self.cap(slot, chosen)-self.charged
                minimum = self.gate(q)
                cash = self.budget-self.reserve-self.charged
                if self.common_pacing and not self.config.reserve:
                    cash = self.budgets['extra']-self.spent['extra']
                if room < minimum or (mate is None and cash < 2*minimum):
                    self.blocked_extras += int(self.prefix(slot)-self.charged >= minimum)
                    continue
                p = q.success if self.config.reliability else 1.
                future, good, bad = self.upcoming(width)[5-index]
                reach = 1. if mate else 1-(1-future/6)**(state.job.deadline-slot)
                predicted = self.terminal.estimate(state, width, p*reach, 0.)
                cost = q.expected if mate else q.expected+p*reach*(future*good+(1-future)*bad)/future
                elements.append((predicted-self.price*cost/OUTCOME_UNIT, chosen))
        return elements

    def settle_observed(self, choice, context, roster, accepted, cost, censored, loss, elapsed):
        before = self.price
        if choice is not None:
            self.model.observe(choice.width, context, roster, accepted, cost, elapsed, censored)
        super().settle(choice, context, roster, accepted, cost, censored, loss)
        # All paid attempts, including failed base attempts, contribute to the dual.
        self.price = (max(0., before+self.config.dual_step*(cost-self.budget/self.horizon)/OUTCOME_UNIT)
                      if self.config.dual else 0.)
