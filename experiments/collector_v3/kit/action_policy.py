"""Opt-in action-level models; no labels for unchosen actions or subset actions.

The survival expert models the time to full roster coverage as ONE event. It
factorizes time hazards, never worker or gateway probabilities. Short-history
events retain generation time. Only delivered rewards enter reward statistics.
The ensemble and resource pacing are research algorithms, not a regret theorem.
"""

from collections import deque
from itertools import combinations

import numpy as np

from model import ARMS, CHANNELS, EXTRA, SLA, USE


def mirror_value_table(gains, remaining, slots):
    """Finite-horizon iid marginal-gain value table, including zero inventory."""
    gains = np.asarray(gains, float)
    if gains.ndim != 1 or not gains.size or not np.isfinite(gains).all():
        raise ValueError("Nonempty finite scalar gains required")
    gains = np.clip(gains, 0.0, 1.0)
    table = np.zeros((slots + 1, remaining + 1))
    for n in range(1, slots + 1):
        old = table[n - 1]
        table[n, 1:] = np.mean(np.maximum(old[1:, None], gains[None, :] + old[:-1, None]), axis=1)
    return table


def mirror_opportunity_price(gains, remaining, slots):
    """Exact empirical-iid scalar inventory DP; site coupling is only approximate.

    Return V(slots-1,b)-V(slots-1,b-1), in units of accepted rounds.
    The empirical distribution contains past-context predictions, not outcomes
    of unchosen actions. This is not a forecast of an unknown change point.
    """
    if remaining <= 0:
        return 1.0
    if remaining >= slots:
        return 0.0
    gains = np.asarray(gains, float)
    if gains.size == 0:
        return 0.25
    if gains.ndim != 1 or not np.isfinite(gains).all():
        raise ValueError("Finite scalar gains required")
    gains = np.clip(gains, 0.0, 1.0)
    table = mirror_value_table(gains, remaining, slots - 1)
    return float(np.clip(table[-1, remaining] - table[-1, remaining - 1], 0.0, 1.0))


def square_probabilities(values, feasible, temperature):
    """SquareCB inverse-gap distribution for bounded, rescaled Lagrangian scores.

    Positive propensities are logged. SquareCB's theorem additionally requires
    a suitable online regression regret bound and realizability; neither is
    asserted for the present adaptive empirical survival oracle.
    """
    ix = np.flatnonzero(feasible)
    if not len(ix):
        raise ValueError("No feasible action")
    score = values[ix]
    best = int(np.argmax(score))
    scale = max(1.0, float(np.ptp(score)))
    p = 1.0 / (len(ix) + temperature * (score[best] - score) / scale)
    p[best] = 0.0
    p[best] = 1.0 - p.sum()
    result = np.zeros(len(values))
    result[ix] = p
    return result


class ActionPolicy:
    """Single-episode adapter with the same decide/observe contract as Policy.

    Settings: window is short memory, ridge is hierarchical pseudo-count,
    alpha sets inverse exploration temperature (0 gives greedy), eta is the
    historical dual step size, lp_window bounds the context reservoir.
    Fixed-share aggregation uses squared loss, rate 2 and share .02.
    """

    def __init__(
        self,
        settings,
        runs,
        population,
        k,
        horizon,
        budget,
        seed=53,
        gateway_caps=None,
        fixed_prices=None,
    ):
        if (
            runs != 1
            or gateway_caps is None
            or not 0 < k <= population
            or horizon <= 0
            or not 0 <= budget <= horizon
        ):
            raise ValueError("Action models need one episode and explicit site caps")
        if settings.mode not in {
            "action_ensemble_dp",
            "action_ensemble_pd",
            "action_ensemble_lp",
            "action_long",
            "action_no_survival",
            "action_oful",
        }:
            raise ValueError("Unknown action architecture")
        if (
            type(settings.delay) is not int
            or settings.delay < 0
            or type(settings.window) is not int
            or settings.window < 1
            or type(settings.lp_window) is not int
            or settings.lp_window < 2
            or not np.isfinite(
                [settings.ridge, settings.alpha, settings.eta, settings.initial_price]
            ).all()
            or settings.ridge <= 0
            or settings.alpha < 0
            or settings.eta < 0
        ):
            raise ValueError("Invalid action-model settings")
        self.s = settings
        self.n, self.k, self.h, self.budget = population, k, horizon, budget
        self.cohorts = list(combinations(range(population), k))
        self.context_ids = {r: i for i, r in enumerate(self.cohorts)}
        self.nc = len(self.cohorts)
        self.caps = np.asarray(gateway_caps, int).copy()
        if self.caps.shape != (1, CHANNELS) or np.any(self.caps < 0):
            raise ValueError("Invalid site caps")
        self.spent = np.zeros(1, int)
        self.gateway_spent = np.zeros((1, CHANNELS), int)
        self.price = np.array([settings.initial_price], float)
        self.gprice = np.zeros((1, CHANNELS))
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self.pending = deque()
        self.short_events = deque()
        # long/short x cohort (last row pooled) x action x window
        shape = (2, self.nc + 1, len(ARMS), len(SLA))
        self.count = np.zeros(shape)
        self.win = np.zeros(shape)
        self.risk = np.zeros(shape)
        self.event = np.zeros(shape)
        self.active = np.array(
            [
                True,
                settings.mode != "action_long",
                settings.mode not in ("action_long", "action_no_survival"),
            ]
        )
        self.weights = self.active.astype(float) / self.active.sum()
        self.history = deque(maxlen=settings.lp_window)
        self.last = None
        self.expired_labels = 0
        self.delivered_rewards = 0
        self.lp_prices = None
        self.dp_table = None

    def _id(self, roster):
        roster = np.asarray(roster)
        if (
            roster.shape != (1, self.k)
            or not np.issubdtype(roster.dtype, np.integer)
            or len(set(roster[0])) != self.k
            or np.any(roster < 0)
            or np.any(roster >= self.n)
        ):
            raise ValueError("Invalid current roster")
        return self.context_ids[tuple(sorted(map(int, roster[0])))]

    def _change(self, item, memory, sign):
        for context in (item["context"], self.nc):
            a, c = item["arm"], item["window"]
            self.count[memory, context, a, c] += sign
            self.win[memory, context, a, c] += sign * item["reward"]
            self.risk[memory, context, a] += sign * item["risk"]
            self.event[memory, context, a] += sign * item["event"]

    def _advance(self):
        while self.short_events and self.short_events[0]["time"] < self.t - self.s.window:
            self._change(self.short_events.popleft(), 1, -1)
        while self.pending and self.pending[0]["due"] <= self.t:
            item = self.pending.popleft()
            loss = (item["expert_prediction"] - item["reward"]) ** 2
            w = self.weights * np.exp(-2.0 * loss)
            w /= w.sum()
            self.weights = 0.98 * w + 0.02 * self.active / self.active.sum()
            self._change(item, 0, 1)
            self.delivered_rewards += 1
            if item["time"] >= self.t - self.s.window:
                self._change(item, 1, 1)
                # Delivery order is generation order for the declared common delay.
                self.short_events.append(item)
            else:
                self.expired_labels += 1

    def _binary(self, memory, context, c):
        pooled = (0.5 + self.win[memory, self.nc, :, c]) / (1.0 + self.count[memory, self.nc, :, c])
        if not self.s.use_current_roster:
            return pooled
        return (self.win[memory, context, :, c] + self.s.ridge * pooled) / (
            self.count[memory, context, :, c] + self.s.ridge
        )

    def _survival(self, context, c):
        # Beta(.5,.5) is a regularizer, not a calibrated confidence interval.
        pooled = (0.5 + self.event[1, self.nc]) / (1.0 + self.risk[1, self.nc])
        hazard = pooled
        if self.s.use_current_roster:
            hazard = (self.event[1, context] + self.s.ridge * pooled) / (
                self.risk[1, context] + self.s.ridge
            )
        return 1.0 - np.prod(1.0 - hazard[:, : c + 1], axis=1)

    def _predict(self, context, c):
        experts = np.stack(
            (self._binary(0, context, c), self._binary(1, context, c), self._survival(context, c))
        )
        if self.s.mode == "action_long":
            weights = np.array([1.0, 0.0, 0.0])
        elif self.s.mode == "action_no_survival":
            weights = self.weights.copy()
            weights[2] = 0
            weights /= weights.sum()
        else:
            weights = self.weights
        return np.clip(weights @ experts, 0.0, 1.0), experts

    def _resource_prices(self, predictions, context, c):
        fee, gp = float(self.price[0]), self.gprice[0].copy()
        if self.s.price_rule == "zero":
            return 0.0, np.zeros(CHANNELS)
        if self.s.mode == "action_ensemble_lp" and self.t >= 12 and self.t % 12 == 0:
            from treasury import shadow

            values = np.stack([self._predict(j, d)[0] for j, d in self.history])
            rate = np.r_[self.budget - self.spent[0], self.caps[0] - self.gateway_spent[0]] / (
                self.h - self.t
            )
            self.lp_prices = shadow(values, rate)
        if self.s.mode == "action_ensemble_lp" and self.lp_prices is not None:
            fee, gp = self.lp_prices[0], self.lp_prices[1:].copy()
        if self.s.mode in ("action_ensemble_dp", "action_long", "action_no_survival"):
            remaining, slots = int(self.budget - self.spent[0]), self.h - self.t
            if remaining <= 0:
                fee = 1.0
            elif remaining >= slots:
                fee = 0.0
            else:
                # Freeze a rescored empirical forecast for at most 12 decisions.
                if self.dp_table is None or self.t % 12 == 0:
                    gains = []
                    site_ok = np.all(self.gateway_spent[0] + USE <= self.caps[0], axis=1)
                    for j, d in self.history:
                        values = self._predict(j, d)[0] - USE @ gp
                        single = values[:CHANNELS][site_ok[:CHANNELS]]
                        pair = values[CHANNELS:][site_ok[CHANNELS:]]
                        if len(single) and len(pair):
                            gains.append(max(0.0, float(pair.max() - single.max())))
                    if gains:
                        self.dp_table = mirror_value_table(gains, remaining, slots - 1)
                fee = (
                    0.25
                    if self.dp_table is None
                    else float(
                        np.clip(
                            self.dp_table[slots - 1, remaining]
                            - self.dp_table[slots - 1, remaining - 1],
                            0.0,
                            1.0,
                        )
                    )
                )
        return float(fee), gp

    def decide(self, c, roster, forced_arm=None):
        if self.last is not None or self.t >= self.h:
            raise ValueError("Observe once per decision and respect the horizon")
        if (
            isinstance(c, (bool, np.bool_))
            or not isinstance(c, (int, np.integer))
            or not 0 <= c < len(SLA)
        ):
            raise ValueError("Invalid proof window")
        c = int(c)
        context = self._id(roster)
        self._advance()
        predictions, experts = self._predict(context, c)
        feasible = np.all(self.gateway_spent[0] + USE <= self.caps[0], axis=1)
        feasible &= (~EXTRA) | (self.spent[0] < self.budget)
        if self.s.allowed_arms is not None:
            feasible &= np.isin(np.arange(len(ARMS)), self.s.allowed_arms)
        if not feasible.any():
            raise ValueError("No feasible collector action")
        fee, gp = self._resource_prices(predictions, context, c)
        score = predictions - fee * EXTRA - USE @ gp
        if self.s.alpha == 0:
            p = np.zeros(len(ARMS))
            best = np.flatnonzero(feasible & (score >= score[feasible].max() - 1.0e-12))
            p[best] = 1.0 / len(best)
        else:
            p = square_probabilities(score, feasible, 1.0 / self.s.alpha)
        if forced_arm is not None:
            if (
                type(forced_arm) is not int
                or not 0 <= forced_arm < len(ARMS)
                or not feasible[forced_arm]
            ):
                raise ValueError("Forced action is infeasible")
            arm = forced_arm
        else:
            arm = int(self.rng.choice(len(ARMS), p=p))
        before, gbefore = self.price.copy(), self.gprice.copy()
        target = (self.budget - self.spent[0]) / (self.h - self.t)
        gtarget = (self.caps[0] - self.gateway_spent[0]) / (self.h - self.t)
        self.price = np.maximum(0.0, self.price + self.s.eta * (int(EXTRA[arm]) - target))
        self.gprice = np.maximum(0.0, self.gprice + self.s.eta * (USE[arm] - gtarget))
        self.spent += EXTRA[arm]
        self.gateway_spent += USE[arm]
        self.last = dict(
            time=self.t,
            context=context,
            window=c,
            arm=arm,
            expert_prediction=experts[:, arm].copy(),
        )
        self.history.append((context, c))
        self.last_decision = dict(
            step=self.t + 1,
            window_class=c,
            roster=np.asarray(roster).tolist(),
            arm=[arm],
            predictions=[predictions.tolist()],
            penalized_scores=[[float(score[a]) if feasible[a] else None for a in range(len(ARMS))]],
            feasible_arms=[feasible.tolist()],
            chosen_probability=[float(p[arm])],
            action_probabilities=[p.tolist()],
            forced_diagnostic=forced_arm is not None,
            price_before=before.tolist(),
            price_after=self.price.tolist(),
            gateway_prices_before=gbefore.tolist(),
            gateway_prices_after=self.gprice.tolist(),
            effective_mirror_price=[fee],
            effective_gateway_prices=[gp.tolist()],
            mirror_spent=self.spent.tolist(),
            gateway_spent=self.gateway_spent.tolist(),
            pending_labels=len(self.pending),
            delivered_rewards=self.delivered_rewards,
            path_mean_prediction=None,
            path_pooled_prediction=None,
            expert_weights=self.weights.tolist(),
            expert_predictions=experts.tolist(),
            expired_labels=self.expired_labels,
        )
        return np.array([arm])

    def observe(self, readings, reward, attempted=None, *, observation_horizon_ms=None):
        if self.last is None:
            raise ValueError("No unmatched decision")
        x = np.asarray(readings, float)
        y = np.asarray(reward, float)
        mask = np.ones_like(x, bool) if attempted is None else np.asarray(attempted, bool)
        if (
            x.shape != (1, self.k, 2)
            or mask.shape != x.shape
            or y.shape != (1,)
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
            or np.any(y < 0)
            or np.any(y > 1)
        ):
            raise ValueError("Invalid observed feedback")
        item = self.last.copy()
        c, a = item["window"], item["arm"]
        cutoff = (
            float(SLA[c])
            if observation_horizon_ms is None
            else float(np.asarray(observation_horizon_ms).reshape(-1)[0])
        )
        if not np.isfinite(cutoff) or cutoff < 0:
            raise ValueError("Invalid observation horizon")
        cutoff = min(cutoff, float(SLA[c]))
        x, mask = x[0, :, : len(ARMS[a])], mask[0, :, : len(ARMS[a])]
        # All selected paths must have been executed. This eligibility check is
        # made before considering positive readings; no positive-only salvage.
        risk, events = np.zeros(len(SLA)), np.zeros(len(SLA))
        if mask.all():
            good = (x > 0) & (x <= cutoff)
            coverage = np.where(good, x, np.inf).min(axis=1).max()
            lo = 0.0
            for j, end in enumerate(SLA):
                if end <= cutoff and coverage > lo:
                    risk[j] = 1.0
                    events[j] = float(coverage <= end)
                lo = end
        item.update(due=self.t + self.s.delay, reward=float(y[0]), risk=risk, event=events)
        self.pending.append(item)
        self.last = None
        self.t += 1
