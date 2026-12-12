"""Common verified-action adapter for historical and modern policies."""

from dataclasses import dataclass
from math import ceil, log, sqrt

import numpy as np

from ..resilient_tasks.policy import ResilientScheduler, VARIANTS
from ..resilient_tasks.runner import controller
from ..verified_tasks.estimates import BASE_WIDTH, OUTCOME_UNIT, UPGRADE
from ..verified_tasks.policy import Choice
from ..verified_tasks.windows import PAIR_ID


HISTORICAL = ('legacy16', 'exact_pd', 'pooled_point')
EXTERNAL = ('edf', 'aup_d', 'resolving', 'fedcompass', 'exponential')
FAMILIES = (*HISTORICAL, 'switch', *EXTERNAL)


class SwitchPlanner(ResilientScheduler):
    """Same queue, reserve and dual state across numerical planning modes."""

    def __init__(self, budget, calibration, setup):
        super().__init__(budget, calibration, setup, VARIANTS['no_bonus'], heterogeneous=False)
        self.mode_counts = dict(exact=0, short_mc=0, refined_mc=0)
        self.mc_batch = 12

    def planning_size(self, slot, jobs, upcoming):
        left = self.horizon-slot
        # Exact evaluation of the same model for bounded small states.
        if len(jobs) <= 2 and max(d for d, _ in jobs) <= 4 or left <= 2:
            return min(2, left), 0
        # Budget pressure and poor links make a missed complement more expensive.
        available = max(1, self.budget-self.charged)
        average_p = sum(q[0] for q in upcoming)/len(upcoming)
        pressured = self.reserve >= .75*available or average_p <= .72 or len(jobs) >= 5
        return min(4 if pressured else 3, left), self.mc_batch

    def window_values(self, window, jobs, root, draws, samples):
        if not samples:
            self.mode_counts['exact'] += 1
            return super().window_values(window, jobs, root, draws, samples)
        choices = [None, *root]
        paths = window.draw(draws, 4*samples)
        first = window.evaluate(jobs, choices, paths[:samples])
        order = np.argsort(first)
        top, runner = order[-1], order[-2]
        second = window.evaluate(jobs, choices, paths[samples:2*samples])
        other = np.argsort(second)
        error = abs((first[top]-first[runner])-(second[top]-second[runner]))
        if top == other[-1] and first[top]-first[runner] > max(.015, error):
            self.mode_counts['short_mc'] += 1
            return [(a+b)/2 for a, b in zip(first, second, strict=True)]
        self.mode_counts['refined_mc'] += 1
        tail = window.evaluate(jobs, choices, paths[2*samples:])
        return [(a+b+2*c)/4 for a, b, c in zip(first, second, tail, strict=True)]

    def settle_observed(self, choice, context, roster, accepted, cost, censored, loss, elapsed):
        price, before = self.price, self.charged
        super().settle_observed(choice, context, roster, accepted, cost, censored, loss, elapsed)
        pace = (self.budget-before)/(self.horizon-self.slot+1)
        self.price = max(0., price+self.config.dual_step*(cost-pace)/OUTCOME_UNIT)


@dataclass(frozen=True)
class Offer:
    action: Choice
    value: float
    optimistic: float
    expected: float
    lower: float
    duration: float


class Competitor(ResilientScheduler):
    """Expose the same receipt menu with one-request marginal feedback."""

    def __init__(self, budget, calibration, setup, method):
        super().__init__(budget, calibration, setup, VARIANTS['no_bonus'], heterogeneous=False)
        self.method = method
        self.q = self.rate = self.debit = 0.
        self.history = []
        self.assigned = {}
        self.rows = calibration['observations']
        self.eta_by_width = {}
        self.requests_hint = setup.get('requests_hint', self.horizon/4)
        self.values_hint = setup.get('value_hint', self.requests_hint)
        self.control_epsilon = .20
        self.confirmed_quote = 0.
        self.support = {}
        for width in (BASE_WIDTH, *UPGRADE):
            for context in range(3):
                rows = [r for r in self.rows if r['width'] == width and r['context'] == context and not r['censored']]
                self.support[width, context] = len(rows)+6
                self.eta_by_width[width, context] = float(np.mean([r.get('elapsed_s', .66) for r in rows] or [1.]))

    def menu(self, slot, context, roster):
        current = PAIR_ID[roster]
        offers = []
        upcoming = {w: self.upcoming(w) for w in (BASE_WIDTH, *UPGRADE)}
        for state in self.active():
            job, left = state.job, state.job.deadline-slot
            widths = UPGRADE if BASE_WIDTH in state.complete else (BASE_WIDTH,)
            for width in widths:
                if width in state.complete:
                    continue
                parts = state.receipts.get(width, set())
                if roster in parts:
                    continue
                mate = self.complement(roster, parts)
                if mate is None and (left == 0 or parts and width in UPGRADE):
                    continue
                action = Choice(job.id, width, mate, 'base' if width == BASE_WIDTH else 'extra')
                q = self.model.estimates(width)[6*context+current]
                if self.cap(slot, action)-self.charged < q.gate:
                    continue
                if width == BASE_WIDTH:
                    future = upcoming[width]
                    existing = sum(future[5-PAIR_ID[r]][0] for r in parts)/6
                    new = future[5-current][0]/6
                    marginal = (1-existing)**left
                    if mate is None:
                        marginal -= max(0., 1-existing-new)**left
                        if not parts:
                            mean_p = sum(q[0] for q in future)/6
                            # The null action may begin this request later.
                            # Subtract its isolated first-and-complement value.
                            wait = sum((1-mean_p)**i*mean_p*(1-(1-mean_p/6)**(left-i-1))
                                       for i in range(max(0, left-1)))
                            marginal = max(0., marginal-wait)
                else:
                    p = upcoming[width][5-current][0]/6
                    marginal = self.terminal.estimate(state, width, 1. if mate else 1-(1-p)**left, 0.)
                count = self.support[width, context]
                pad = min(.40, sqrt(log(max(2, self.horizon))/(2*count)))
                # AUPD uses optimism in reward and a lower estimate of cost.
                lower = max(0., q.expected-pad*max(q.accepted, q.rejected))/OUTCOME_UNIT
                duration = self.eta_by_width[width, context]
                offers.append(Offer(action, q.success*marginal, min(1., q.success+pad)*marginal,
                                    q.expected/OUTCOME_UNIT, lower, duration))
        return offers

    @staticmethod
    def resolve_price(history, rate):
        """One-resource empirical convex dual solved by monotone subgradients."""
        if not history:
            return 0.
        if rate <= 0.:
            return max((gain/cost for row in history for gain, cost in row if cost > 0), default=0.)
        lo, hi = 0., max((gain/cost for row in history for gain, cost in row if cost > 0), default=0.)
        for _ in range(24):
            middle = (lo+hi)/2
            demand = sum(max(row, key=lambda a: (a[0]-middle*a[1], -a[1]))[1] for row in history)
            if demand > rate*len(history):
                lo = middle
            else:
                hi = middle
        return hi

    def compass(self, offers, slot):
        compatible = []
        late, opening = [], []
        groups = [g for g in self.assigned.values() if g[1] >= slot]
        for item in offers:
            a = item.action
            deadline = self.jobs[a.job].job.deadline
            target, latest, _ = self.assigned.get((a.job, a.width), (deadline, deadline, 1.))
            # The discrete extensions are widths; their expected durations
            # replace the per-local-step runtime of an original Compass client.
            slots_per_width = max(.08, item.duration)/1.8
            speed = slots_per_width/(a.width/BASE_WIDTH)
            steps = int((target-slot)/speed)
            if a.finish and a.width/BASE_WIDTH <= steps <= 3 and slot <= latest:
                compatible.append((steps, -target, -a.job, item))
            elif a.finish:
                late.append((-deadline, -a.job, item))
            elif not self.jobs[a.job].receipts.get(a.width):
                eta = max((int((arrive+3*fastest-slot)/speed) for arrive, _, fastest in groups if arrive > slot),
                          default=3)
                preferred = min(3, max(1, eta))
                if a.width == BASE_WIDTH or a.width/BASE_WIDTH <= preferred:
                    opening.append((a.width == BASE_WIDTH, -deadline, a.width, -a.job, item))
        if compatible:
            return max(compatible, key=lambda x: x[:-1])[-1]
        if late:
            return max(late, key=lambda x: x[:-1])[-1]
        if opening:
            return max(opening, key=lambda x: x[:-1])[-1]
        return None

    def choose(self, slot, context, roster):
        self.model.begin(context)
        offers = self.menu(slot, context, roster)
        b = self.budget/(self.horizon*OUTCOME_UNIT)
        option = None
        self.confirmed_quote = 0.
        if self.method == 'fedcompass':
            option = self.compass(offers, slot)
        elif self.method == 'aup_d':
            weight = self.q/(b*sqrt(self.horizon))
            option = self.positive(offers, lambda a: a.optimistic-weight*a.lower)
            self.confirmed_quote = option.lower if option else 0.
        elif self.method == 'resolving':
            history = self.history or [self.options(offers)]
            rate = (self.budget-self.charged)/((self.horizon-slot+1)*OUTCOME_UNIT)
            self.rate = self.resolve_price(history, rate)
            option = self.positive(offers, lambda a: a.value-self.rate*a.expected)
            self.history.append(self.options(offers))
        elif self.method == 'exponential':
            eps = self.control_epsilon
            capacity = self.budget/OUTCOME_UNIT
            delta = 8*log(self.horizon*2/eps)/(eps*capacity)
            initial = self.values_hint*4*log(self.horizon*2/eps)/self.horizon
            deviation = self.charged/OUTCOME_UNIT-b*(slot-1)*(1-eps)
            # Algorithm 1 stops when realized cumulative use overtakes the
            # sample estimate by epsilon * B/2. Keep that stopping rule.
            if not self.debit:
                posted = initial*np.exp(min(32., delta*deviation))
                option = self.positive(offers, lambda a: a.value-posted*a.expected)
        return option.action if option else None

    @staticmethod
    def positive(offers, score):
        choice = max(offers, key=lambda a: (score(a), a.action.finish, -a.action.job), default=None)
        return choice if choice is not None and score(choice) > 0 else None

    @staticmethod
    def options(offers):
        return [(0., 0.), *((a.value, a.expected) for a in offers)]

    def settle_observed(self, choice, context, roster, accepted, cost, censored, loss, elapsed):
        super().settle_observed(choice, context, roster, accepted, cost, censored, loss, elapsed)
        if choice and not censored:
            key = choice.width, context
            self.support[key] += 1
            self.eta_by_width[key] += .2*(min(1.8, elapsed)-self.eta_by_width[key])
        if self.method == 'aup_d':
            self.q = max(0., self.q+self.confirmed_quote-self.budget/(self.horizon*OUTCOME_UNIT))
            self.price = self.q/(self.budget/(self.horizon*OUTCOME_UNIT)*sqrt(self.horizon))
        elif self.method == 'resolving':
            self.price = self.rate
        elif self.method == 'exponential':
            eps = self.control_epsilon
            self.debit = self.debit or self.charged >= self.budget*((1-eps)*self.slot/self.horizon+eps/2)
        elif choice and accepted and choice.finish:
            self.assigned.pop((choice.job, choice.width), None)
        elif choice and accepted:
            deadline = self.jobs[choice.job].job.deadline
            j = 5-PAIR_ID[roster]
            predicted = min(deadline, self.slot+ceil(6/self.upcoming(choice.width)[j][0]))
            latest = min(deadline, self.slot+ceil(1.2*(predicted-self.slot)))
            speed = max(.08, self.eta_by_width[choice.width, context])/1.8/(choice.width/BASE_WIDTH)
            self.assigned[choice.job, choice.width] = predicted, latest, speed


def make_policy(budget, calibration, setup, method, variant):
    if variant not in (0, 1):
        raise ValueError('Each family has two prespecified pacing variants')
    factor = (1., .68)[variant]
    setup = dict(setup, burst_scale=factor)
    if method == 'switch':
        return SwitchPlanner(budget, calibration, setup)
    if method in EXTERNAL and method != 'edf':
        return Competitor(budget, calibration, setup, method)
    queue = controller(budget, calibration, setup, method, VARIANTS)
    queue.burst = {k: round(v*factor) for k, v in queue.burst.items()}
    return queue
