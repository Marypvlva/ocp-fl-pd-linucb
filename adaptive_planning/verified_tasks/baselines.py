"""EDF, RTDeepIoT stage planning and rolling OR-Tools CP-SAT adaptations."""

from collections import defaultdict
from dataclasses import dataclass
from math import ceil

import numpy as np

from .decks import HORIZON
from .estimates import BASE_WIDTH, UPGRADE, PairedQualityGain, gain_features
from .policy import BudgetedQueue, Choice
from .windows import PAIRS, PAIR_ID


REWARD_STEP = .0005


@dataclass(frozen=True)
class Option:
    job: int
    deadline: int
    choice: Choice | None
    slots: int
    charge: int
    gain: int
    wait_for: int | None = None


class ExternalScheduler(BudgetedQueue):
    """Share receipt settlement and forecasts, with independent dispatch rules."""

    def __init__(self, budget, calibration, name, setup):
        super().__init__(budget, calibration, setup)
        self.paired = PairedQualityGain(calibration['quality'])
        self.dispatch = name
        self.edf_width = setup.get('edf_widths', {}).get(str(budget), setup['width'])
        self.optimizations = 0
        self.optimal = 0

    def choose(self, slot, context, roster):
        active = self.active()
        unfinished = [s for s in active if BASE_WIDTH not in s.complete]
        base, backups = self.base_offers(slot, roster, unfinished)
        backups = self.admit_backups(slot, active, backups)
        if self.dispatch == 'cp_sat' and (base or backups):
            menus = self.mandatory_options(slot, context, roster, active, base+backups)
            action = self.optimize(menus, slot, 'base')
            if action is not None:
                return action
        if base:
            return self.edf(base)
        # Backfill a missing base with an additional compatible path when the
        # regular EDF queue is blocked. All baselines can charge it to base.
        if backups:
            if self.dispatch == 'edf':
                return self.edf(backups)
            if self.dispatch == 'rtdeepiot':
                menus = self.mandatory_options(slot, context, roster, active, backups)
                selected = depth_dp(menus, slot, lambda d: self.allowance('base', d)-self.spent['base'])
                action = next((o.choice for o in selected if o.choice is not None), None)
                if action is not None:
                    return action
        room = self.allowance('extra', slot)-self.spent['extra']
        if room < self.quote[BASE_WIDTH]:
            return None
        menus = self.options(slot, context, roster, active, room)
        if not any(o.choice is not None for family in menus for o in family):
            return None
        if self.dispatch == 'edf':
            ready = [o for family in menus for o in family if o.choice]
            return min(ready, key=lambda o: (o.deadline, -int(o.choice.finish), o.job, o.choice.width)).choice
        if self.dispatch == 'rtdeepiot':
            selected = depth_dp(menus, slot, lambda d: self.allowance('extra', d)-self.spent['extra'])
            return next((o.choice for o in selected if o.choice is not None), None)
        return self.optimize(menus, slot, 'extra')

    def observe_completion(self, state, width, loss):
        if width in UPGRADE:
            job = state.job
            x = gain_features(job.domain, job.samples, state.base_loss, width)
            self.paired.observe(x, state.base_loss, loss)
        super().observe_completion(state, width, loss)

    def edf(self, offers):
        return min(offers, key=lambda a: (self.jobs[a.job].job.deadline, -int(a.finish), a.job))

    def admit_backups(self, slot, active, candidates):
        if not candidates:
            return []
        quote = self.quote[BASE_WIDTH]
        required = quote
        for state in sorted(active, key=lambda s: s.job.deadline):
            if BASE_WIDTH in state.complete:
                continue
            required += quote*(1 if state.receipts.get(BASE_WIDTH) else 2)
            if required > self.allowance('base', state.job.deadline)-self.spent['base']:
                return []
        predicted_arrivals = ceil(max(0, HORIZON-11-slot)/5)
        return candidates if required+2*predicted_arrivals*quote <= self.budgets['base']-self.spent['base'] else []

    def mandatory_options(self, slot, context, roster, active, offers):
        """Use current readiness and conditional forecasts for mandatory stages."""
        actions = {a.job: a for a in offers}
        p_now, _, bill_now = self.channel.estimate(BASE_WIDTH, context, roster, False)
        p_next, _, bill_next = np.mean([self.channel.estimate(BASE_WIDTH, c, r, False)
                                       for c in range(3) for r in PAIRS], axis=0)
        menus = []
        for state in sorted(active, key=lambda s: (s.job.deadline, s.job.id)):
            if BASE_WIDTH in state.complete:
                continue
            job = state.job
            remain = job.deadline-slot
            partial = state.receipts.get(BASE_WIDTH, set())
            risk = 1-p_next/6
            conditional = 1-(1-len(partial)*p_next/6)**remain
            value = self.quality.estimate(job, BASE_WIDTH)
            future_needed = 1 if partial else 2
            family = []
            if remain >= future_needed:
                # With no receipt, integrate the time to the first success
                # and the subsequent time to the matching independent draw.
                wait = conditional if partial else sum((1-p_next)**k*p_next*(1-risk**(remain-k-1))
                                                        for k in range(remain-1))
                cohort = 5-PAIR_ID[next(iter(partial))] if len(partial) == 1 else None
                family.append(Option(job.id, job.deadline, None, future_needed, ceil(bill_next*future_needed),
                                     max(1, round(wait*value/REWARD_STEP)), cohort))
            choice = actions.get(job.id)
            if choice:
                more = 1 if choice.finish else 1-(1-(len(partial)+1)*p_next/6)**remain
                gain = p_now*more+(1-p_now)*conditional
                needed = 1 if choice.finish else 2
                target = 5-PAIR_ID[roster] if not partial else None
                family.append(Option(job.id, job.deadline, choice, needed, ceil(bill_now+(needed-1)*bill_next),
                                     max(1, round(gain*value/REWARD_STEP)), target))
            if family:
                menus.append(family)
        return menus

    def options(self, slot, context, roster, active, room):
        estimates = {w: self.channel.estimate(w, context, roster, False) for w in (BASE_WIDTH, *UPGRADE)}
        opposite = PAIRS[5-PAIR_ID[roster]]
        future = {w: tuple(np.mean([self.channel.estimate(w, c, opposite, False)[i]
                                    for c in range(3)]) for i in (0, 2)) for w in estimates}
        open_cost = sum(self.quote[w] for s in active for w in s.receipts if w in UPGRADE and w not in s.complete)
        remaining = self.budgets['extra']-self.spent['extra']
        menus = []
        for state in sorted(active, key=lambda s: (s.job.deadline, s.job.id)):
            job = state.job
            left = job.deadline-slot
            family = []
            if BASE_WIDTH not in state.complete:
                partial = state.receipts.get(BASE_WIDTH, set())
                if partial and roster not in partial:
                    mate = self.complement(roster, partial)
                    p, _, bill = estimates[BASE_WIDTH]
                    f = future[BASE_WIDTH][0]/6
                    missed = (1-len(partial)*f)**left
                    improvement = missed if mate else missed-(1-(len(partial)+1)*f)**left
                    gain = p*improvement*self.quality.estimate(job, BASE_WIDTH)
                    if gain >= REWARD_STEP:
                        family.append(Option(job.id, job.deadline, Choice(job.id, BASE_WIDTH, mate, 'extra'),
                                             1, ceil(bill), round(gain/REWARD_STEP)))
            else:
                pending = sorted(w for w in UPGRADE if w in state.receipts and w not in state.complete)
                levels = pending or ((self.edf_width,) if self.dispatch == 'edf' else UPGRADE)
                for width in levels:
                    if width in state.complete:
                        continue
                    p, _, bill = estimates[width]
                    q_future, future_cost = future[width]
                    gain = self.paired.estimate(state, width, 0.)
                    if gain < REWARD_STEP:
                        continue
                    partial = state.receipts.get(width, set())
                    partner = self.complement(roster, partial)
                    quote = self.quote[width]
                    if partner is not None and room >= quote:
                        family.append(Option(job.id, job.deadline, Choice(job.id, width, partner, 'extra'),
                                             1, ceil(bill), max(1, round(p*gain/REWARD_STEP))))
                    elif partial and left > 0:
                        when = 1-(1-len(partial)*q_future/6)**left
                        wait_for = 5-PAIR_ID[next(iter(partial))] if len(partial) == 1 else None
                        family.append(Option(job.id, job.deadline, None, 1, ceil(future_cost),
                                             max(1, round(when*gain/REWARD_STEP)), wait_for))
                    elif not partial and left > 0 and room >= quote and remaining >= open_cost+2*quote:
                        when = 1-(1-q_future/6)**left
                        family.append(Option(job.id, job.deadline, Choice(job.id, width, None, 'extra'),
                                             2, ceil(bill+future_cost), max(1, round(p*when*gain/REWARD_STEP)),
                                             5-PAIR_ID[roster]))
                    if self.dispatch == 'cp_sat' and not partial and left > 1 and remaining >= open_cost+2*quote:
                        when = 1-(1-q_future/6)**(left-1)
                        family.append(Option(job.id, job.deadline, None, 2, ceil(2*future_cost),
                                             max(1, round(q_future*when*gain/REWARD_STEP))))
            if family:
                menus.append(family)
        return menus

    def optimize(self, menus, slot, fund):
        """Choose stages on a rolling horizon with certified-cohort capacity."""
        from ortools.sat.python import cp_model

        model = cp_model.CpModel()
        options = [o for group in menus for o in group]
        variables = [model.new_bool_var(f'x{i}') for i in range(len(options))]
        chosen = list(zip(options, variables, strict=True))
        by_job = defaultdict(list)
        for o, x in chosen:
            by_job[o.job].append(x)
        for choices in by_job.values():
            model.add_at_most_one(choices)
        # A plan can reserve future slots for multiple jobs. Execute at most one first step.
        model.add(sum(x for o, x in chosen if o.choice is not None) <= 1)
        for deadline in sorted({o.deadline for o in options}):
            prefix = [(o, x) for o, x in chosen if o.deadline <= deadline]
            model.add(sum(o.slots*x for o, x in prefix) <= deadline-slot+1)
            model.add(sum(o.charge*x for o, x in prefix) <= self.allowance(fund, deadline)-self.spent[fund])
            for cohort in {o.wait_for for o, _ in prefix if o.wait_for is not None}:
                model.add(sum(x for o, x in prefix if o.wait_for == cohort) <= ceil((deadline-slot)/6))
        weights = len(options)+1
        model.maximize(sum((weights*o.gain+int(o.choice is not None))*x for o, x in chosen))
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        solver.parameters.max_deterministic_time = .02
        self.optimizations += 1
        status = solver.solve(model)
        self.optimal += int(status == cp_model.OPTIMAL)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return None
        return next((o.choice for o, x in chosen if o.choice is not None and solver.value(x)), None)


def depth_dp(menus, slot, allowance):
    """RTDeepIoT's deadline-ordered depth DP, with a second resource dimension."""
    front = {(0, 0): (0, ())}
    for family in menus:
        deadline = family[0].deadline
        limit = allowance(deadline)
        updated = dict(front)
        for (used, reward), (spent, selected) in front.items():
            for o in family:
                cost = spent+o.charge
                slots = used+o.slots
                if slots > deadline-slot+1 or cost > limit:
                    continue
                key = slots, reward+o.gain
                previous = updated.get(key)
                if previous is None or cost < previous[0]:
                    updated[key] = cost, (*selected, o)
        front = updated
    best = max(front, key=lambda key: (key[1], -front[key][0], -key[0]))
    return front[best][1]
