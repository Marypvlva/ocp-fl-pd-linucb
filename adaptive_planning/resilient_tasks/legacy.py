"""Reproduce the original 16-calendar window policy on the current queue."""

import numpy as np

from ..verified_tasks.decks import HORIZON
from ..verified_tasks.policy import Scheduler
from ..verified_tasks.windows import PAIRS


class LegacyWindows(Scheduler):
    @staticmethod
    def project(projection, offers):
        span, samples = projection.span, 16
        rng = np.random.default_rng([850421, projection.slot])
        scenarios = rng.integers(len(PAIRS), size=(span, samples))
        deadlines = np.asarray(projection.deadlines)-projection.slot
        values = []
        for offer in offers:
            initial, _ = projection.start(offer)
            states = np.broadcast_to(initial, (samples, len(initial))).copy()
            charges = np.ones(samples, dtype=np.int16)
            for i, (rosters, cap) in enumerate(zip(scenarios, projection.capacity, strict=True), 1):
                left = deadlines-i
                matched = (states > 0) & ((states & (1 << (5-rosters))[:, None]) != 0)
                ready = (matched & (left >= 0)) | ((states == 0) & (left > 0))
                priority = np.where(ready, matched*HORIZON-left, -2*HORIZON)
                selected = np.argmax(priority, axis=1)
                rows = np.flatnonzero(np.any(ready, axis=1) & (charges < cap))
                jobs = selected[rows]
                states[rows, jobs] = np.where(matched[rows, jobs], -1, 1 << rosters[rows])
                charges[rows] += 1
            values.append(np.mean(np.sum(states == -1, axis=1)))
        return values
