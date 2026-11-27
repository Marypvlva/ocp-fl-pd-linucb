"""Read-only archive audit, causal reconstruction and dependence support.

No off-policy value is estimated. Only anonymized scientific aggregates leave
the unpacked directories; operational cloud logs and addresses are not copied.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from analysis_program import table, write_json
from action_local import chosen_mean
from action_policy import ActionPolicy
from gateway_study import caps
from model import ARMS, SLA, Settings
from program import read_plan
from replay_program import reconstruct


def compare_recorded_state(actual, rebuilt, path=""):
    """Check every recorded field recursively, including after-choice prices."""
    if isinstance(actual, dict):
        for key, value in actual.items():
            if key not in rebuilt:
                raise AssertionError("Missing reconstructed field: " + path + "/" + key)
            compare_recorded_state(value, rebuilt[key], path + "/" + key)
    elif isinstance(actual, list):
        if len(actual) != len(rebuilt):
            raise AssertionError("Reconstructed shape mismatch: " + path)
        for i, (a, b) in enumerate(zip(actual, rebuilt)):
            compare_recorded_state(a, b, path + "/" + str(i))
    elif actual is None or isinstance(actual, (str, bool)):
        if actual != rebuilt:
            raise AssertionError("Reconstructed value mismatch: " + path)
    elif not np.isclose(actual, rebuilt, atol=1e-9, rtol=1e-9):
        raise AssertionError("Reconstructed number mismatch: " + path)


def analyze(verified, output):
    from deploy.timeweb.summarize import audit

    output.mkdir(parents=True, exist_ok=False)
    inventory, totals, support, shadows = [], [], [], []
    for version in ("v061", "v070"):
        for root in sorted((verified / version).rglob("plan.json")):
            directory = root.parent
            plan, digest = read_plan(root)
            certified = audit(directory)
            if not certified["complete"]:
                raise ValueError("Incomplete historical plan")
            SLA[:] = plan["windows_ms"]
            count = 0
            for index, seed in enumerate(plan["seeds"]):
                for mode in plan["modes"]:
                    replay = reconstruct(directory, seed, mode)
                    files = sorted((directory / f"{seed}_{mode}").glob("round-*.json"))
                    actual = [json.loads(f.read_text()) for f in files]
                    if len(actual) != len(replay) or len(actual) != plan["horizon"]:
                        raise ValueError("Historical episode length")
                    for r, rec in zip(actual, replay):
                        compare_recorded_state(r.get("policy_decision", {}), rec)
                    count += len(actual)
                    by = defaultdict(list)
                    invited, applied = Counter(), Counter()
                    for r in actual:
                        phase = (r["round"] - 1) // 40
                        a = ARMS.index(tuple(r["gateways"]))
                        context = tuple(sorted(r["selected"]))
                        by[(phase, r["window_ms"], a, context)].append(r)
                        invited.update(r["selected"])
                        if r["accepted"]:
                            applied.update(r["selected"])
                    for (phase, window, a, context), seq in by.items():
                        patterns = Counter()
                        for r in seq:
                            x = np.array(r.get("path_readings", []))
                            if x.size:
                                patterns["".join(map(str, (x.ravel() > 0).astype(int)))] += 1
                        support.append(
                            dict(
                                version=version,
                                series=directory.name,
                                seed=seed,
                                policy=mode,
                                phase=phase,
                                window_ms=window,
                                arm=a,
                                roster=list(context),
                                observations=len(seq),
                                successes=sum(r["accepted"] for r in seq),
                                patterns=dict(patterns),
                            )
                        )
                    b = actual[-1]["byte_ledger"]["spent"]
                    totals.append(
                        dict(
                            version=version,
                            series=directory.name,
                            seed=seed,
                            policy=mode,
                            rounds=len(actual),
                            accepted=sum(r["accepted"] for r in actual),
                            bytes=b,
                            mirror=actual[-1]["mirror"],
                            denied_frames=actual[-1]["byte_ledger"]["denied_frames"],
                            bytes_per_accepted=b / sum(r["accepted"] for r in actual)
                            if any(r["accepted"] for r in actual)
                            else None,
                            invited=[invited[i] for i in range(plan["population"])],
                            applied=[applied[i] for i in range(plan["population"])],
                            causal_actions_exact=True,
                            recorded_states_exact=bool(actual[0].get("policy_decision")),
                        )
                    )
                    if (
                        version == "v070"
                        and directory.name == "booking_windows_cpu"
                        and mode == "joint"
                    ):
                        s = Settings(
                            mode="action_ensemble_dp",
                            alpha=0.02,
                            ridge=4.0,
                            window=32,
                            lp_window=32,
                            delay=2,
                            feedback_rule="eligible",
                        )
                        shadow = ActionPolicy(
                            s,
                            1,
                            plan["population"],
                            plan["k"],
                            plan["horizon"],
                            plan["mirror_limit"],
                            53,
                            caps(index, plan["horizon"], plan.get("site_fraction", 0.2))[None],
                        )
                        for r, rec in zip(actual, replay):
                            a = ARMS.index(tuple(r["gateways"]))
                            c = plan["windows_ms"].index(r["window_ms"])
                            roster = np.array([r["selected"]])
                            shadow.decide(c, roster, forced_arm=a)
                            q = chosen_mean(shadow, a, c, roster[0])
                            p = np.array(rec["path_mean_prediction"][0])
                            joint_mean = float(
                                np.prod(1.0 - np.prod(1.0 - p[:, list(ARMS[a])], axis=1))
                            )
                            y = int(r["accepted"])
                            mask = np.array(r["path_observed"], bool)
                            if r["byte_ledger"]["denied_frames"]:
                                mask[:] = False
                            cutoff = r["metrics"].get("collector_phase_budget_ms", 0.0)
                            shadow.observe(
                                np.array(r["path_readings"]),
                                np.array([y]),
                                mask,
                                observation_horizon_ms=cutoff,
                            )
                            shadows.append(
                                dict(
                                    seed=seed,
                                    round=r["round"],
                                    phase=(r["round"] - 1) // 40,
                                    arm=a,
                                    accepted=y,
                                    joint_mean=joint_mean,
                                    action_mean=q,
                                    joint_brier=(joint_mean - y) ** 2,
                                    action_brier=(q - y) ** 2,
                                    horizon_recorded="collector_phase_budget_ms" in r["metrics"],
                                )
                            )
            inventory.append(
                dict(
                    version=version,
                    series=directory.name,
                    plan_sha256=digest,
                    rounds=count,
                    episodes=len(plan["seeds"]) * len(plan["modes"]),
                    independent_seed_blocks=len(plan["seeds"]),
                    signed_receipts_and_ledger=True,
                    exact_causal_actions=True,
                )
            )
            print(json.dumps(inventory[-1]), flush=True)
    table(output / "episodes.csv", totals, latex=False)
    table(output / "dependence_support.csv", support, latex=False)
    table(output / "E5_same_history_forecasts.csv", shadows, latex=False)
    write_json(
        output / "integrity.json",
        dict(
            plans=inventory,
            rounds=sum(r["rounds"] for r in inventory),
            versions_not_pooled=True,
            scope="Observed chosen actions only; no counterfactual values; seed/time blocks are sampling units. Raw operational logs are not exported.",
        ),
    )
    pairs = [r for r in support if r["arm"] >= 4]
    write_json(
        output / "support_summary.json",
        dict(
            pair_rounds=sum(r["observations"] for r in pairs),
            pair_strata=len(pairs),
            pair_strata_lt5=sum(r["observations"] < 5 for r in pairs),
            v070_E5_pair_rounds=sum(
                r["observations"]
                for r in pairs
                if r["version"] == "v070" and r["series"] == "booking_windows_cpu"
            ),
            caution="Adaptive action selection and pooling over latent load prevent causal correlation estimates from raw pooled covariance. No latent mixture parameters are fitted.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("verified", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    analyze(a.verified, a.out)
