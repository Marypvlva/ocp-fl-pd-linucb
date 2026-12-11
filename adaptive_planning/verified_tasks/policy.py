"""Certified-window scheduling of mandatory work and PD-LinUCB refinement."""

from dataclasses import dataclass, field
from math import ceil

import numpy as np

from .decks import HORIZON
from .estimates import BASE_WIDTH, OUTCOME_UNIT, UPGRADE, LinearQuality, LinearReceipts, TerminalGain
from .windows import Projection, best_action
from .workload import UNIFORM_LOSS, Request


MAX_REQUESTS = (HORIZON-12)//4+1


@dataclass(frozen=True)
class Choice:
    job: int
    width: int
    partner: tuple[int, int] | None
    fund: str

    @property
    def finish(self):
        return self.partner is not None


@dataclass
class JobState:
    job: Request
    receipts: dict[int, set[tuple[int, int]]] = field(default_factory=dict)
    complete: set[int] = field(default_factory=set)
    best_loss: float = UNIFORM_LOSS
    best_width: int | None = None
    base_loss: float | None = None


class BudgetedQueue:
    """Settle a charged action once and enforce the two measured prefix limits."""

    def __init__(self, budget, calibration, setup):
        self.horizon = setup.get('horizon', HORIZON)
        self.last_release = setup.get('last_release', self.horizon-8)
        self.jobs: dict[int, JobState] = {}
        self.quote = {int(width): cost for width, cost in calibration['reserve'].items()}
        maximum = setup.get('maximum_requests', (self.horizon-12)//4+1)
        floor = ceil(2.10*maximum*self.quote[BASE_WIDTH])
        self.budgets = dict(base=min(budget, floor), extra=max(0, budget-floor))
        self.burst = dict(base=2*self.quote[BASE_WIDTH], extra=max(self.quote.values()))
        self.spent = dict(base=0, extra=0)
        self.slot = 0
        self.open = False
        hyper = setup['hyper']
        self.alpha, self.price, self.eta = hyper['alpha'], hyper['price'], hyper['eta']
        self.channel = LinearReceipts(calibration['observations'], self.alpha)
        self.quality = LinearQuality(calibration['quality'])

    def begin(self, slot, arrivals):
        if self.open or slot != self.slot+1 or not 1 <= slot <= self.horizon:
            raise ValueError('Slots must advance after settlement')
        for job in arrivals:
            if job.start != slot or job.id in self.jobs:
                raise ValueError('Expected a new request released in the current slot')
            self.jobs[job.id] = JobState(job)
        self.slot, self.open = slot, True

    def active(self):
        return [s for s in self.jobs.values() if s.job.deadline >= self.slot]

    def allowance(self, fund, slot):
        limit = self.budgets[fund]
        return min(limit, limit*slot//self.horizon+self.burst[fund])

    def cap(self, slot, choice):
        if choice is None:
            return sum(self.allowance(fund, slot) for fund in self.budgets)
        other = 'base' if choice.fund == 'extra' else 'extra'
        return self.spent[other]+self.allowance(choice.fund, slot)

    @staticmethod
    def complement(roster, partial):
        return next((other for other in sorted(partial) if set(roster).isdisjoint(other)), None)

    def base_offers(self, slot, roster, unfinished):
        normal, backup = [], []
        if self.allowance('base', slot)-self.spent['base'] < self.quote[BASE_WIDTH]:
            return normal, backup
        for state in unfinished:
            parts = state.receipts.get(BASE_WIDTH, set())
            mate = self.complement(roster, parts)
            if mate is not None or (not parts and state.job.deadline > slot):
                normal.append(Choice(state.job.id, BASE_WIDTH, mate, 'base'))
            elif parts and roster not in parts and state.job.deadline > slot:
                backup.append(Choice(state.job.id, BASE_WIDTH, None, 'base'))
        return normal, backup

    def settle(self, choice, context, roster, success, cost, censored, loss):
        if not self.open:
            raise ValueError('No unsettled slot')
        if not 0 <= cost <= self.cap(self.slot, choice)-sum(self.spent.values()):
            raise ValueError('Charge exceeds assigned balance')
        if choice is None:
            if success or cost or censored or loss is not None:
                raise ValueError('A skipped slot cannot have a receipt or charge')
        else:
            state = self.jobs[choice.job]
            parts = state.receipts.get(choice.width, set())
            if state.job.deadline < self.slot or choice.width in state.complete or roster in parts:
                raise ValueError('Action does not belong to an active, unfulfilled stage')
            if choice.partner != self.complement(roster, parts) or (success and choice.finish) != (loss is not None):
                raise ValueError('Completion must consume a verified complementary receipt')
            self.spent[choice.fund] += cost
            if not censored:
                self.channel.observe(choice.width, context, roster, success, cost)
            if success:
                state.receipts.setdefault(choice.width, set()).add(roster)
                if choice.finish:
                    state.complete.add(choice.width)
                    self.observe_completion(state, choice.width, loss)
                    if loss < state.best_loss:
                        state.best_loss, state.best_width = loss, choice.width
        discretionary = cost if choice is not None and choice.fund == 'extra' else 0
        target = self.budgets['extra']/self.horizon
        self.price = max(0., self.price+self.eta*(discretionary-target)/OUTCOME_UNIT)
        self.open = False

    def observe_completion(self, state, width, loss):
        if width == BASE_WIDTH:
            state.base_loss = loss
        self.quality.observe(state.job.domain, state.job.samples, width, loss)


class Scheduler(BudgetedQueue):
    def __init__(self, budget, calibration, setup):
        super().__init__(budget, calibration, setup)
        self.terminal = TerminalGain(calibration['quality'])
        self.projections = 0
        self.changed_base_decisions = 0

    def choose(self, slot, context, roster):
        if self.slot != slot or not self.open:
            raise ValueError('Release the current requests before choosing')
        active = self.active()
        unfinished = [s for s in active if BASE_WIDTH not in s.complete]
        normal, backup = self.base_offers(slot, roster, unfinished)
        if not normal:
            return self.optional(slot, context, roster, active)
        default = min(normal, key=lambda a: (-int(a.finish), self.jobs[a.job].job.deadline, a.job))
        offers = normal+backup
        stop = max(s.job.deadline for s in unfinished)
        if len(unfinished) < 2 or len(offers) < 2 or stop <= slot:
            return default
        unit = self.quote[BASE_WIDTH]
        capacity = [(self.allowance('base', t)-self.spent['base'])//unit for t in range(slot+1, stop+1)]
        projection = Projection(slot, roster, unfinished, capacity, BASE_WIDTH)
        scores = self.project(projection, offers)
        choice = best_action(offers, scores, default)
        self.projections += 1
        self.changed_base_decisions += int(choice != default)
        return choice

    @staticmethod
    def project(projection, offers):
        return projection.exact(offers)[0]

    def optional(self, slot, context, roster, active):
        room = self.allowance('extra', slot)-self.spent['extra']
        if room < self.quote[BASE_WIDTH]:
            return None
        remaining = self.budgets['extra']-self.spent['extra']
        opposite = tuple(i for i in range(4) if i not in roster)
        current = {w: self.channel.estimate(w, context, roster, False) for w in (BASE_WIDTH, *UPGRADE)}
        future = {w: np.mean([self.channel.estimate(w, c, opposite, False) for c in range(3)], axis=0)
                  for w in current}
        committed = sum(self.quote[w] for s in active for w in s.receipts if w in UPGRADE and w not in s.complete)
        points = []
        for state in active:
            job = state.job
            left = job.deadline-slot
            if BASE_WIDTH not in state.complete:
                parts = state.receipts.get(BASE_WIDTH, set())
                if not parts or roster in parts or left == 0:
                    continue
                mate = self.complement(roster, parts)
                q = future[BASE_WIDTH][0]/6
                miss = (1-len(parts)*q)**left
                reduction = miss if mate else miss-(1-(len(parts)+1)*q)**left
                p, _, bill = current[BASE_WIDTH]
                value = p*self.quality.estimate(job, BASE_WIDTH)*reduction
                choice = Choice(job.id, BASE_WIDTH, mate, 'extra')
                points.append(((value-self.price*bill/OUTCOME_UNIT, int(choice.finish), -job.deadline), choice))
                continue
            outstanding = tuple(w for w in UPGRADE if w in state.receipts and w not in state.complete)
            for width in outstanding or UPGRADE:
                if width in state.complete or room < self.quote[width]:
                    continue
                partial = state.receipts.get(width, set())
                mate = self.complement(roster, partial)
                if mate is None and (partial or left == 0 or remaining < committed+2*self.quote[width]):
                    continue
                p, _, bill = current[width]
                q, _, future_bill = future[width]
                reach = 1. if mate else 1-(1-q/6)**left
                gain = self.terminal.estimate(state, width, p*reach, self.alpha)
                cost = bill if mate else bill+p*reach*future_bill/q
                choice = Choice(job.id, width, mate, 'extra')
                points.append(((gain-self.price*cost/OUTCOME_UNIT, int(choice.finish), -job.deadline), choice))
        if not points:
            return None
        rank, choice = max(points, key=lambda item: item[0])
        return choice if rank[0] > 0 else None

    def observe_completion(self, state, width, loss):
        if width in UPGRADE:
            job = state.job
            self.terminal.observe(job.domain, job.samples, width, state.best_loss, loss)
        super().observe_completion(state, width, loss)
