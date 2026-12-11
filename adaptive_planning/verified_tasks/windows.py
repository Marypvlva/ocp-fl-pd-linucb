"""Exact continuation values for independent uniform certified cohorts."""

from functools import lru_cache
from itertools import combinations

import numpy as np

PAIRS = tuple(combinations(range(4), 2))
PAIR_ID = {pair: index for index, pair in enumerate(PAIRS)}


class Projection:
    """One current decision and an EDF continuation on uniform 2-of-4 draws."""

    def __init__(self, slot, roster, unfinished, capacity, base_width):
        self.slot = slot
        self.roster = PAIR_ID[roster]
        self.jobs = {s.job.id: i for i, s in enumerate(unfinished)}
        self.deadlines = tuple(s.job.deadline for s in unfinished)
        self.initial = tuple(sum(1 << PAIR_ID[p] for p in s.receipts.get(base_width, ())) for s in unfinished)
        self.span = max(self.deadlines)-slot
        self.capacity = tuple(capacity)
        if len(self.capacity) != self.span:
            raise ValueError('Capacity must cover the projection horizon')

    def start(self, action):
        states = list(self.initial)
        i = self.jobs[action.job]
        states[i] = -1 if action.finish else states[i] | (1 << self.roster)
        return tuple(states), int(action.finish)

    def exact(self, actions):
        order = sorted(range(len(self.deadlines)), key=lambda j: (self.deadlines[j], j))
        active = [tuple(j for j in order if self.deadlines[j] >= self.slot+i+1) for i in range(self.span)]
        opens = [tuple(j for j in jobs if self.deadlines[j] > self.slot+i+1) for i, jobs in enumerate(active)]
        expiring = [tuple(j for j in jobs if self.deadlines[j] == self.slot+i+1) for i, jobs in enumerate(active)]

        def advance(i, masks, paid):
            if expiring[i]:
                updated = list(masks)
                for j in expiring[i]:
                    updated[j] = -1
                masks = tuple(updated)
            return value(i+1, masks, paid)

        @lru_cache(maxsize=None)
        def value(i, masks, paid):
            if i == self.span or not any(masks[j] >= 0 for j in active[i]):
                return 0.
            if paid >= self.capacity[i]:
                return advance(i, masks, paid)
            pending = [(j, masks[j]) for j in active[i] if masks[j] > 0]
            first = next((j for j in opens[i] if masks[j] == 0), None)
            outcomes = []
            for r in range(len(PAIRS)):
                bit = 1 << (5-r)
                matching = next((j for j, mask in pending if mask & bit), None)
                if matching is not None:
                    updated = masks[:matching]+(-1,)+masks[matching+1:]
                    outcomes.append(1+advance(i, updated, paid+1))
                elif first is not None:
                    updated = masks[:first]+(1 << r,)+masks[first+1:]
                    outcomes.append(advance(i, updated, paid+1))
                else:
                    outcomes.append(advance(i, masks, paid))
            return sum(outcomes)/len(PAIRS)

        scores = []
        for action in actions:
            initial, completed = self.start(action)
            scores.append(completed+value(0, initial, 1))
        count = value.cache_info().currsize
        value.cache_clear()
        return np.asarray(scores), count


def best_action(actions, scores, default):
    best = float(np.max(scores))
    for action, score in zip(actions, scores, strict=True):
        if action == default and score >= best-1e-12:
            return action
    return actions[int(np.argmax(scores))]
