"""Matched finite-window expectation and common-random-number rollout."""

from collections import defaultdict
from functools import lru_cache

from ..verified_tasks.windows import PAIRS


BITS = tuple(1 << r for r in range(len(PAIRS)))
COMPLEMENTS = BITS[::-1]


class StateLimit(RuntimeError):
    pass


class Window:
    """Evaluate root actions under one causal, completion-first continuation.

    Jobs are (deadline offset, received-mask). State keys omit identity because
    all base jobs have the same weight and equivalent futures at equal deadline.
    """

    def __init__(self, quotes, arrivals, span, balance, price, unreleased, episode_end, limit=14_000):
        self.quotes, self.arrivals, self.span = quotes, arrivals, span
        self.balance, self.price, self.limit = balance, price, limit
        self.states = 0
        self.unreleased, self.episode_end = unreleased, episode_end

    @staticmethod
    def update(jobs, index, bit, finish):
        updated = list(jobs)
        deadline, mask = updated.pop(index)
        if not finish:
            updated.append((deadline, mask | bit))
        return tuple(sorted(updated))

    def future(self, step, jobs, budget, roster, arrives):
        jobs = tuple(j for j in jobs if j[0] >= step)
        if arrives:
            jobs = tuple(sorted((*jobs, (min(self.episode_end, step+self.arrivals[1]), 0))))
        quote = self.quotes[roster]
        if budget-self.unreleased[step-1] < max(quote[1:]):
            return jobs, -1, False
        for index, (_, mask) in enumerate(jobs):
            if mask & COMPLEMENTS[roster]:
                return jobs, index, True
        for index, (deadline, mask) in enumerate(jobs):
            if not mask and deadline > step:
                return jobs, index, False
        return jobs, -1, False

    @lru_cache(maxsize=4096)
    def terminal(self, jobs, budget):
        total, bills = 0., 0.
        p = sum(q[0] for q in self.quotes)/6
        cost = sum(q[0]*q[1]+(1-q[0])*q[2] for q in self.quotes)/6
        for deadline, mask in jobs:
            left = deadline-self.span
            if left <= 0:
                continue
            if mask:
                rate = sum(q[0] for r, q in enumerate(self.quotes) if mask & COMPLEMENTS[r])/6
                reach = 1-(1-rate)**left
                total += reach
                bills += reach*cost/max(.10, p)
            elif left >= 2:
                rate = p/6
                reach = sum((1-p)**i*p*(1-(1-rate)**(left-i-1)) for i in range(left-1))
                total += reach
                bills += 2*reach*cost/max(.10, p)
        fraction = min(1., budget/bills) if bills else 1.
        return fraction*(total-self.price*bills)

    def evaluate(self, jobs, offers, draw=None):
        def accepted(current, i, r, finish):
            return self.update(current, i, BITS[r], finish)

        @lru_cache(maxsize=None)
        def exact(t, current, remaining):
            if t > self.span:
                return self.terminal(current, remaining)
            self.states += 1
            if self.states > self.limit:
                raise StateLimit(self.states)
            # Coalesce equivalent branches before evaluating the continuation.
            transitions = defaultdict(float)
            arrival_p = self.arrivals[0][t-1]
            for arrive, weight in ((False, 1-arrival_p), (True, arrival_p)):
                if not weight:
                    continue
                for r, (p, yes, no) in enumerate(self.quotes):
                    active, i, finish = self.future(t, current, remaining, r, arrive)
                    if i < 0:
                        transitions[(active, remaining, 0.)] += weight/6
                    else:
                        transitions[(accepted(active, i, r, finish), remaining-yes,
                                     int(finish)-self.price*yes)] += weight*p/6
                        transitions[(active, remaining-no, -self.price*no)] += weight*(1-p)/6
            return sum(prob*(pay+exact(t+1, state, cash))
                       for (state, cash, pay), prob in transitions.items())

        def replay(current, remaining, path):
            value = 0.
            for t, (r, arrive, uniform) in enumerate(path, 1):
                current, i, finish = self.future(t, current, remaining, r, arrive)
                if i < 0:
                    continue
                p, yes, no = self.quotes[r]
                if uniform < p:
                    current = accepted(current, i, r, finish)
                    value += int(finish)-self.price*yes
                    remaining -= yes
                else:
                    value -= self.price*no
                    remaining -= no
            return value+self.terminal(current, remaining)

        def score(offer, continuation):
            if offer is None:
                return continuation(jobs, self.balance)
            index, roster, finish, p, yes, no = offer
            taken = accepted(jobs, index, roster, finish)
            return p*(int(finish)-self.price*yes+continuation(taken, max(0, self.balance-yes))) + (
                (1-p)*(-self.price*no+continuation(jobs, max(0, self.balance-no))))

        try:
            if draw is None:
                return [score(a, lambda s, b: exact(1, s, b)) for a in offers]
            return [score(a, lambda s, b: sum(replay(s, b, path) for path in draw)/len(draw)) for a in offers]
        finally:
            exact.cache_clear()
            self.terminal.cache_clear()

    def draw(self, rng, samples):
        rosters = rng.integers(len(PAIRS), size=(samples, self.span)).tolist()
        u = rng.random((samples, self.span)).tolist()
        arrivals = (rng.random((samples, self.span)) < self.arrivals[0]).tolist()
        return [tuple(zip(r, a, p, strict=True)) for r, a, p in zip(rosters, arrivals, u, strict=True)]
