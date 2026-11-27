"""Frozen local action-model experiment: prepare -> tune -> validate -> analyze.

Synthetic action interference and jointly generated delays are evaluator-only.
No cloud endpoint, environment schedule or unchosen feedback enters a policy.
"""

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from model import ARMS, SLA, Settings
from policy_factory import make_policy
from analysis_program import table, write_json
from statistics_program import holm, paired

BASE = Settings(alpha=0.15, eta=0.2, initial_price=0.25, delay=2)
BASELINES = ("joint", "matched_recent", "article_pd", "legacy_lp_mean")
CASES = ("independent", "abrupt", "gradual", "shared_host", "interference", "global_outage")


def candidates():
    action = replace(BASE, alpha=0.02, ridge=4.0, window=32, lp_window=32, feedback_rule="eligible")
    grid = dict(
        joint=[replace(BASE, alpha=a) for a in (0.05, 0.15, 0.3)],
        matched_recent=[replace(BASE, mode="recent", eta=e) for e in (0.05, 0.1, 0.2)],
        article_pd=[
            replace(BASE, mode="article_pd", alpha=a, eta=0.05, initial_price=0.0)
            for a in (0.5, 1.0, 2.0)
        ],
        legacy_lp_mean=[replace(BASE, mode="lp_mean", lp_window=w) for w in (24, 48, 96)],
        action_oful=[
            replace(BASE, mode="action_oful", alpha=0.0, ridge=r) for r in (0.25, 1.0, 4.0)
        ],
    )
    for name in ("action_ensemble_dp", "action_ensemble_pd", "action_ensemble_lp"):
        grid[name] = [replace(action, mode=name, window=w) for w in (16, 32, 64)]
    return grid


def source_hashes():
    names = (
        "action_local.py",
        "action_policy.py",
        "action_oful.py",
        "model.py",
        "memory_policy.py",
        "article_policy.py",
        "policy_factory.py",
        "treasury.py",
        "statistics_program.py",
    )
    paths = [Path(__file__).with_name(n) for n in names]
    paths += [ROOT / "adaptive_planning/pd_linucb.py", ROOT / "docs/joint_action/PROTOCOL_RU.md"]
    return {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in paths}


def prepare(output):
    if output.exists():
        raise ValueError("Manifest is immutable")
    spec = dict(
        schema=1,
        horizons=[120, 480],
        population=4,
        k=2,
        windows_ms=[27.0, 35.0, 46.0],
        cases=list(CASES),
        quota_fractions=[0.1, 0.5],
        mirror_fraction=0.1,
        diagnostic_seeds=list(range(280001, 280005)),
        tuning_seeds=list(range(281001, 281007)),
        validation_seeds=list(range(282001, 282025)),
        candidates={n: [asdict(s) for s in seq] for n, seq in candidates().items()},
        primary_candidate="action_ensemble_dp",
        comparator_rule="best tuned baseline mean; ties: fewer mirrors, then listed order",
        primary="mean accepted fraction, equally weighted 24 cells within a seed",
        source_sha256=source_hashes(),
        base_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        python=sys.version,
        platform=platform.platform(),
        scope="New synthetic held-out seeds; historical data never confirm new policies; no FL training, TCP or EVM in this local benchmark.",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, spec)
    return spec


def read_manifest(path):
    spec = json.loads(path.read_text())
    if source_hashes() != spec["source_sha256"]:
        raise ValueError("Sources changed after freeze; use a new manifest")
    seed_sets = [set(spec[k]) for k in ("diagnostic_seeds", "tuning_seeds", "validation_seeds")]
    if any(seed_sets[i] & seed_sets[j] for i in range(3) for j in range(i)):
        raise ValueError("Seed namespaces overlap")
    return spec, sha256(path.read_bytes()).hexdigest()


def world(spec, seed, case, horizon):
    """All stochastic arrays are exogenous; even action interference is fixed."""
    if case not in (*CASES, "ceiling"):
        raise ValueError("Unknown regime")
    n, k, h = spec["population"], spec["k"], horizon
    rng = np.random.default_rng(np.random.SeedSequence([seed, h, 1801]))
    roster = np.stack([rng.choice(n, k, replace=False) for _ in range(h)])
    classes = np.concatenate([rng.permutation(3) for _ in range((h + 2) // 3)])[:h]
    scales = rng.uniform(12, 55, (n, 4))
    alternative = np.roll(scales, 1, axis=1)
    switches = [int(rng.uniform(0.25, 0.4) * h), int(rng.uniform(0.65, 0.8) * h)]
    blend = np.zeros(h)
    if case == "abrupt":
        blend[switches[0] : switches[1]] = 1.0
    elif case == "gradual":
        blend = (1.0 - np.cos(np.linspace(0.0, 2.0 * np.pi, h))) / 2.0
    scale = (1.0 - blend[:, None, None]) * scales + blend[:, None, None] * alternative
    if case == "ceiling":
        scale = np.full_like(scale, 6.0)
    values = 3.0 + rng.exponential(scale)
    # Same underlying innovations across regimes: negative controls are paired.
    host_busy = rng.random((h, 2)) < 0.25
    host_load = 30.0 + rng.exponential(15.0, (h, 2))
    if case == "shared_host":
        for g in range(4):
            values[:, :, g] += (host_busy[:, g // 2] * host_load[:, g // 2])[:, None]
    failures = rng.random(values.shape) < (0.002 if case == "ceiling" else 0.03)
    values[failures] = -1.0
    outage = rng.random(h) < 0.22
    if case == "global_outage":
        values[outage] = -1.0
    extra = np.zeros((h, len(ARMS), 4))
    jitter = rng.uniform(15.0, 35.0, h)
    if case == "interference":
        for a, gateways in enumerate(ARMS):
            if len(gateways) == 2 and gateways[0] // 2 == gateways[1] // 2:
                extra[:, a, list(gateways)] = jitter[:, None]
    digest = sha256()
    for arr in (values, roster, classes, extra):
        digest.update(np.ascontiguousarray(arr).tobytes())
    return dict(
        values=values,
        roster=roster,
        classes=classes,
        extra=extra,
        switches=switches,
        sha256=digest.hexdigest(),
    )


def chosen_mean(policy, a, c, roster):
    d = policy.last_decision
    if d.get("reward_mean") is not None:
        return float(d["reward_mean"][0][a])
    if d.get("article_engine"):
        return float(np.clip(d["article_engine"]["predicted_reward"][a], 0.0, 1.0))
    if d.get("path_mean_prediction") is not None:
        p = np.array(d["path_mean_prediction"][0])
        if policy.s.mode == "recent":
            p = policy.recent[0, roster, :, c]
        return float(np.prod(1.0 - np.prod(1.0 - p[:, list(ARMS[a])], axis=1)))
    return float(d["predictions"][0][a])


def episode(spec, settings, w, quota_fraction, seed, keep_trace=False):
    values, roster, classes = w["values"], w["roster"], w["classes"]
    h, n, _ = values.shape
    k = roster.shape[1]
    cap = np.full((1, 4), int(h * quota_fraction))
    cap[0, :2] = h
    cap = np.roll(cap, seed % 4, axis=1)
    policy = make_policy(settings, 1, n, k, h, int(h * spec["mirror_fraction"]), 53, cap)
    y, actions, predictions, probs, latency = [], [], [], [], []
    planning = []
    for t, raw_c in enumerate(classes):
        c = int(raw_c)
        started = time.perf_counter()
        a = int(policy.decide(c, roster[t][None, :])[0])
        planning.append(time.perf_counter() - started)
        predictions.append(chosen_mean(policy, a, c, roster[t]))
        probabilities = policy.last_decision.get("chosen_probability")
        probs.append(probabilities[0] if probabilities is not None else None)
        readings = np.full((1, k, 2), -1.0)
        full = []
        for j, g in enumerate(ARMS[a]):
            v = values[t, roster[t], g].copy()
            v = np.where(v > 0, v + w["extra"][t, a, g], v)
            full.append(np.where(v > 0, v, np.inf))
            readings[0, :, j] = np.where((v > 0) & (v <= SLA[c]), v, -1.0)
        completion = float(np.stack(full, axis=1).min(axis=1).max())
        success = completion <= SLA[c]
        if settings.feedback_rule == "eligible":
            policy.observe(
                readings,
                np.array([success]),
                np.ones_like(readings, bool),
                observation_horizon_ms=float(SLA[c]),
            )
        else:
            policy.observe(readings, np.array([success]))
        y.append(int(success))
        actions.append(a)
        latency.append(completion if success else None)
    pred, outcome = np.array(predictions), np.array(y)
    pp = np.clip(pred, 1.0e-6, 1.0 - 1.0e-6)
    # Cost model only: a common mandatory FL lower-bound payload plus frames.
    estimated_bytes = int(sum(192400 + 2048 + 128 * k * len(ARMS[a]) for a in actions))
    recovery = []
    for shift in w["switches"]:
        segment = outcome[shift : min(h, shift + h // 3)]
        ix = np.flatnonzero(segment)
        recovery.append(
            dict(
                first_success=int(ix[0] + 1) if len(ix) else None,
                observed_horizon=len(segment),
                censored=not len(ix),
            )
        )
    result = dict(
        horizon=h,
        accepted=int(outcome.sum()),
        fraction=float(outcome.mean()),
        mirror=int(policy.spent[0]),
        site_spent=policy.gateway_spent[0].tolist(),
        site_caps=cap[0].tolist(),
        brier=float(np.mean((pred - outcome) ** 2)),
        log_loss=float(-np.mean(outcome * np.log(pp) + (1 - outcome) * np.log(1 - pp))),
        conditional_coverage_ms=float(np.mean([x for x in latency if x is not None]))
        if any(x is not None for x in latency)
        else None,
        censored_fraction=float(1.0 - outcome.mean()),
        estimated_bytes=estimated_bytes,
        estimated_bytes_per_accepted=estimated_bytes / int(outcome.sum())
        if outcome.sum()
        else None,
        planning_ms_mean=float(np.mean(planning) * 1000),
        planning_ms_p95=float(np.quantile(planning, 0.95) * 1000),
        recovery=recovery,
        world_sha256=w["sha256"],
    )
    if policy.spent[0] > policy.budget or np.any(policy.gateway_spent > cap):
        raise AssertionError("A hard resource constraint was violated")
    if keep_trace:
        result.update(
            outcome=y,
            actions=actions,
            prediction=predictions,
            chosen_probability=probs,
            coverage_ms=latency,
        )
    return result


def evaluate(spec, settings, seeds, keep_trace=False):
    SLA[:] = spec["windows_ms"]
    for seed in seeds:
        for h in spec["horizons"]:
            for case in spec["cases"]:
                w = world(spec, seed, case, h)
                for q in spec["quota_fractions"]:
                    yield dict(
                        seed=seed,
                        case=case,
                        quota_fraction=q,
                        **episode(spec, settings, w, q, seed, keep_trace),
                    )


def tune(manifest, output):
    spec, digest = read_manifest(manifest)
    output.mkdir(parents=True, exist_ok=False)
    chosen, scores = {}, []
    for family, seq in spec["candidates"].items():
        ranking = []
        for i, raw in enumerate(seq):
            rows = list(evaluate(spec, Settings(**raw), spec["tuning_seeds"]))
            score = float(np.mean([r["fraction"] for r in rows]))
            mirrors = float(np.mean([r["mirror"] for r in rows]))
            record = dict(
                family=family, candidate=i, mean=score, mean_mirror=mirrors, episodes=len(rows)
            )
            scores.append(record)
            table(output / f"{family}-{i}.csv", rows, latex=False)
            ranking.append((score, -mirrors, -i, raw))
            print(json.dumps(record), flush=True)
        best = max(ranking, key=lambda r: r[:3])
        chosen[family] = dict(
            index=-best[2], settings=best[3], tuning_mean=best[0], tuning_mirror=-best[1]
        )
    baseline = max(
        BASELINES,
        key=lambda n: (chosen[n]["tuning_mean"], -chosen[n]["tuning_mirror"], -BASELINES.index(n)),
    )
    write_json(
        output / "selection.json",
        dict(
            manifest_sha256=digest,
            chosen=chosen,
            baseline=baseline,
            primary_candidate=spec["primary_candidate"],
            locked_before_validation=True,
        ),
    )
    table(output / "scores.csv", scores)


def validation_settings(choice):
    chosen = {n: Settings(**d["settings"]) for n, d in choice["chosen"].items()}
    base = chosen["action_ensemble_dp"]
    chosen.update(
        joint_eligible=replace(chosen["joint"], feedback_rule="eligible"),
        no_exploration=replace(base, alpha=0.0),
        no_survival=replace(base, mode="action_no_survival"),
        long_only=replace(base, mode="action_long"),
        no_dual=replace(base, price_rule="zero"),
        no_roster=replace(base, use_current_roster=False),
        matched_pd=replace(base, mode="action_ensemble_pd"),
    )
    return chosen


def validate(manifest, selection, output):
    spec, digest = read_manifest(manifest)
    choice = json.loads(selection.read_text())
    if choice["manifest_sha256"] != digest:
        raise ValueError("Selection and manifest mismatch")
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    methods = validation_settings(choice)
    with (output / "episodes.jsonl").open("x") as stream:
        for name, settings in methods.items():
            for row in evaluate(spec, settings, spec["validation_seeds"], keep_trace=True):
                stream.write(json.dumps(dict(family=name, **row), allow_nan=False) + "\n")
            stream.flush()
            print(
                json.dumps(dict(finished=name, elapsed_s=time.perf_counter() - start)), flush=True
            )
    # Predeclared ceiling negative control, never used to choose a method.
    old = SLA.copy()
    SLA[:] = [80.0, 130.0, 200.0]
    ceiling = []
    for seed in spec["validation_seeds"]:
        w = world(spec, seed, "ceiling", 120)
        for name, settings in methods.items():
            ceiling.append(dict(seed=seed, family=name, **episode(spec, settings, w, 0.1, seed)))
    SLA[:] = old
    table(output / "ceiling.csv", ceiling, latex=False)
    write_json(
        output / "provenance.json",
        dict(
            manifest_sha256=digest,
            selection_sha256=sha256(selection.read_bytes()).hexdigest(),
            source_sha256=source_hashes(),
            episodes=len(methods) * len(spec["validation_seeds"]) * 24,
            elapsed_s=time.perf_counter() - start,
            scope=spec["scope"],
            numpy=np.__version__,
        ),
    )


def analyze(validation, selection, output):
    output.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(s) for s in (validation / "episodes.jsonl").read_text().splitlines()]
    choice = json.loads(selection.read_text())
    baseline = choice["baseline"]
    block = defaultdict(dict)
    cells = defaultdict(list)
    for r in rows:
        block[r["family"]].setdefault(r["seed"], []).append(r["fraction"])
        cells[(r["case"], r["horizon"], r["quota_fraction"], r["family"])].append(r)
    means = {n: {s: float(np.mean(seq)) for s, seq in by.items()} for n, by in block.items()}
    contrasts, summaries = {}, []
    for name in means:
        delta = [100.0 * (means[name][s] - means[baseline][s]) for s in sorted(means[name])]
        inference = paired(delta, family=len(means) - 1)
        inference["assumption"] = (
            "Independent synthetic seed blocks; t approximately normal block means; sign-flip symmetry is additional. Not inference about real VMs."
        )
        contrasts[name] = inference
        own = [r for r in rows if r["family"] == name]
        summaries.append(
            dict(
                family=name,
                blocks=len(means[name]),
                accepted_pct=100.0 * np.mean(list(means[name].values())),
                versus_baseline_pp=float(np.mean(delta)),
                ci95_low_pp=inference["ci_t"][0],
                ci95_high_pp=inference["ci_t"][1],
                brier=float(np.mean([r["brier"] for r in own])),
                mirror_fraction=float(np.mean([r["mirror"] / r["horizon"] for r in own])),
                planning_ms_p95_of_episodes=float(
                    np.quantile([r["planning_ms_p95"] for r in own], 0.95)
                ),
            )
        )
    adjusted = holm({n: v["p_exchangeable"] for n, v in contrasts.items() if n != baseline})
    for r in summaries:
        r["holm_p"] = adjusted.get(r["family"])
    table(output / "summary.csv", summaries)
    table(
        output / "cells.csv",
        [
            dict(
                case=c,
                horizon=h,
                quota_fraction=q,
                family=f,
                accepted_pct=100.0 * np.mean([r["fraction"] for r in seq]),
                brier=np.mean([r["brier"] for r in seq]),
                mirror=np.mean([r["mirror"] for r in seq]),
            )
            for (c, h, q, f), seq in cells.items()
        ],
    )
    primary = contrasts[choice["primary_candidate"]]
    # A separate pointwise primary interval: not multiplied by secondary family size.
    primary = dict(primary, ci95_primary=primary["ci_t"])
    write_json(
        output / "statistics.json",
        dict(
            baseline=baseline,
            primary_candidate=choice["primary_candidate"],
            primary=primary,
            secondary=contrasts,
            holm=adjusted,
            block_means=means,
        ),
    )
    print(json.dumps(dict(baseline=baseline, primary=primary), indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("prepare")
    q.add_argument("--out", type=Path, required=True)
    for cmd in ("tune", "validate"):
        q = sub.add_parser(cmd)
        q.add_argument("manifest", type=Path)
        q.add_argument("--out", type=Path, required=True)
        if cmd == "validate":
            q.add_argument("--selection", type=Path, required=True)
    q = sub.add_parser("analyze")
    q.add_argument("validation", type=Path)
    q.add_argument("--selection", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.command == "prepare":
        prepare(a.out)
    elif a.command == "tune":
        tune(a.manifest, a.out)
    elif a.command == "validate":
        validate(a.manifest, a.selection, a.out)
    else:
        analyze(a.validation, a.selection, a.out)


if __name__ == "__main__":
    main()
