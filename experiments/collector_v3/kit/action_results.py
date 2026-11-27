"""Export whole-block contrasts, resource tables, power sensitivity and figures."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[3] / "work/matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import nct, t

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from analysis_program import table, write_json
from statistics_program import holm, paired

LABELS = dict(
    joint="Joint",
    matched_recent="Matched Recent",
    article_pd="Article PD",
    legacy_lp_mean="Legacy LP Mean",
    action_oful="Completed OFUL",
    action_ensemble_dp="Ансамбль + DP",
    action_ensemble_pd="Ансамбль + PD",
    action_ensemble_lp="Ансамбль + LP",
    joint_eligible="Joint eligible",
    no_exploration="Без рандомизации",
    no_survival="Без survival",
    long_only="Только длинная память",
    no_dual="Без ресурсных цен",
    no_roster="Без roster",
    matched_pd="DP заменён на PD",
)
CASES = dict(
    independent="Стационарная",
    abrupt="Резкие изменения",
    gradual="Постепенное изменение",
    shared_host="Общая нагрузка хоста",
    interference="Интерференция пары",
    global_outage="Общий простой",
)


def save(fig, directory, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(directory / f"{name}.{ext}", dpi=190, bbox_inches="tight")
    plt.close(fig)


def positive_power_blocks(sd, difference, power=0.8):
    for n in range(3, 2001):
        if nct.sf(t.ppf(0.975, n - 1), n - 1, math.sqrt(n) * difference / sd) >= power:
            return n
    return None


def build(evidence, verified=None):
    local = evidence / "local"
    stats = json.loads((local / "analysis/statistics.json").read_text())
    rows = [json.loads(s) for s in (local / "validation/episodes.jsonl").read_text().splitlines()]
    main, baseline = stats["primary_candidate"], stats["baseline"]
    out = evidence / "figures"
    out.mkdir(exist_ok=False)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    summaries = list(csv.DictReader((local / "analysis/summary.csv").open()))
    ordered = sorted(summaries, key=lambda r: float(r["accepted_pct"]))
    fig, ax = plt.subplots(figsize=(10, 7.5), layout="constrained")
    for i, r in enumerate(ordered):
        x = float(r["versus_baseline_pp"])
        lo, hi = float(r["ci95_low_pp"]), float(r["ci95_high_pp"])
        color = "#086788" if r["family"] == main else "#8a9299"
        ax.errorbar(x, i, xerr=[[x - lo], [hi - x]], fmt="o", color=color, capsize=3)
    ax.set(
        yticks=range(len(ordered)),
        yticklabels=[LABELS[r["family"]] for r in ordered],
        xlabel=f"Разность с {LABELS[baseline]}, процентные пункты",
        title="Отложенная локальная проверка\n24 seed-блока; точечные 95% t-интервалы",
    )
    ax.axvline(0, color="#333333", lw=1)
    ax.axvspan(3, 5, color="#d6ecd5", alpha=0.6)
    ax.grid(axis="x", alpha=0.2)
    save(fig, out, "01_local_contrasts")

    cells = defaultdict(dict)
    for r in rows:
        if r["family"] in (main, baseline):
            key = r["case"], r["horizon"], r["quota_fraction"], r["seed"]
            cells[key][r["family"]] = r["fraction"]
    cases = list(CASES)
    columns = [(120, 0.1), (120, 0.5), (480, 0.1), (480, 0.5)]
    matrix = np.array(
        [
            [
                np.mean(
                    [100 * (v[main] - v[baseline]) for k, v in cells.items() if k[:3] == (c, h, q)]
                )
                for h, q in columns
            ]
            for c in cases
        ]
    )
    fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
    bound = max(5.0, float(np.abs(matrix).max()))
    im = ax.imshow(matrix, cmap="RdBu", vmin=-bound, vmax=bound, aspect="auto")
    for i in range(len(cases)):
        for j in range(len(columns)):
            ax.text(
                j,
                i,
                f"{matrix[i, j]:+.2f}",
                ha="center",
                va="center",
                color="white" if abs(matrix[i, j]) > 0.65 * bound else "#111111",
            )
    ax.set(
        yticks=range(len(cases)),
        yticklabels=[CASES[c] for c in cases],
        xticks=range(4),
        xticklabels=[f"H={h}\nq={q}" for h, q in columns],
        title=f"Ансамбль + DP минус {LABELS[baseline]}\nВсе 24 ячейки, без отбора выигрышных условий",
    )
    fig.colorbar(im, ax=ax, label="Процентные пункты")
    save(fig, out, "02_all_regimes")

    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["family"]][r["seed"]].append(r["fraction"])
    block = {f: {s: np.mean(v) for s, v in d.items()} for f, d in by.items()}
    strong = {}
    for f in ("joint", "matched_recent", "article_pd", "legacy_lp_mean"):
        strong[f] = paired(
            [100 * (block[main][s] - block[f][s]) for s in sorted(block[main])], family=4
        )
    strong_holm = holm({f: r["p_exchangeable"] for f, r in strong.items()})
    table(
        local / "analysis/main_baseline_contrasts.csv",
        [
            dict(
                baseline=f,
                difference_pp=r["mean"],
                ci95_low_pp=r["ci_t"][0],
                ci95_high_pp=r["ci_t"][1],
                holm_p=strong_holm[f],
            )
            for f, r in strong.items()
        ],
    )
    controls = ("no_exploration", "no_survival", "long_only", "no_dual", "no_roster", "matched_pd")
    contrasts = {}
    for f in controls:
        contrasts[f] = paired(
            [100 * (block[main][s] - block[f][s]) for s in sorted(block[main])],
            family=len(controls),
        )
    hp = holm({f: r["p_exchangeable"] for f, r in contrasts.items()})
    ablations = [
        dict(
            control=f,
            full_minus_control_pp=r["mean"],
            ci95_low_pp=r["ci_t"][0],
            ci95_high_pp=r["ci_t"][1],
            holm_p=hp[f],
        )
        for f, r in contrasts.items()
    ]
    table(local / "analysis/ablations.csv", ablations)
    write_json(local / "analysis/ablation_statistics.json", contrasts)
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    for i, r in enumerate(ablations):
        x = r["full_minus_control_pp"]
        ax.errorbar(
            x,
            i,
            xerr=[[x - r["ci95_low_pp"]], [r["ci95_high_pp"] - x]],
            fmt="o",
            color="#086788",
            capsize=3,
        )
    ax.set(
        yticks=range(len(controls)),
        yticklabels=[LABELS[f] for f in controls],
        xlabel="Полный метод минус абляция, п.п.",
        title="Вклад компонентов на отложенных блоках\nТочечные 95% интервалы; Holm p приведены в таблице",
    )
    ax.axvline(0, color="#333333", lw=1)
    ax.grid(axis="x", alpha=0.2)
    save(fig, out, "03_ablations")

    historical = list(csv.DictReader((evidence / "historical/episodes.csv").open()))
    real = [
        r for r in historical if r["version"] == "v070" and r["series"] == "booking_windows_cpu"
    ]
    methods = (
        "matched_recent",
        "article_pd",
        "joint",
        "legacy_lp_mean",
        "no_dual",
        "no_exploration",
    )
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    for i, f in enumerate(methods):
        seq = [100 * int(r["accepted"]) / int(r["rounds"]) for r in real if r["policy"] == f]
        ax.bar(i, np.mean(seq), width=0.65, color="#b9dce5")
        ax.scatter([i - 0.09, i + 0.09], seq, color="#263238", s=30, zorder=3)
    ax.set(
        xticks=range(len(methods)),
        xticklabels=["Без UCB-бонуса" if f == "no_exploration" else LABELS[f] for f in methods],
        ylabel="Принято раундов, %",
        ylim=(0, 100),
        title="Реальный E5 v0.7.0\nТочки — два исходных seed-блока; доверительные интервалы не заявлены",
    )
    ax.tick_params(axis="x", rotation=18)
    ax.grid(axis="y", alpha=0.2)
    save(fig, out, "04_real_E5")

    shadow = list(csv.DictReader((evidence / "historical/E5_same_history_forecasts.csv").open()))
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    x = np.arange(3)
    for offset, key, label, color in [
        (-0.18, "joint_brier", "Joint mean", "#8a9299"),
        (0.18, "action_brier", "Ансамбль, W=32", "#086788"),
    ]:
        val = [np.mean([float(r[key]) for r in shadow if int(r["phase"]) == p]) for p in range(3)]
        ax.bar(x + offset, val, width=0.34, label=label, color=color)
    ax.set(
        xticks=x,
        xticklabels=["Исходная нагрузка", "После переключения", "После снятия нагрузки"],
        ylabel="Brier loss полного accepted, меньше лучше",
        title="Прогноз на одной истории и действиях Joint\nE5; это не оценка награды новой политики",
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    save(fig, out, "05_same_history_forecast")

    support = list(csv.DictReader((evidence / "historical/dependence_support.csv").open()))
    e5 = [
        r
        for r in support
        if r["version"] == "v070" and r["series"] == "booking_windows_cpu" and int(r["arm"]) >= 4
    ]
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    ax.bar(
        range(1, 5),
        [sum(int(r["observations"]) == i for r in e5) for i in range(1, 5)],
        color="#086788",
    )
    ax.set(
        xticks=range(1, 5),
        xlabel="Число наблюдений в непустой парной страте",
        ylabel="Число страт",
        title="Поддержка оценки зависимости в E5\nСтрата: метод × seed × фаза × окно × пара × roster",
    )
    ax.grid(axis="y", alpha=0.2)
    save(fig, out, "06_dependence_support")

    resource = []
    recovery = []
    for f in by:
        seq = [r for r in rows if r["family"] == f]
        resource.append(
            dict(
                family=f,
                accepted_pct=100 * np.mean([r["fraction"] for r in seq]),
                estimated_kbytes_per_accept=np.mean(
                    [
                        r["estimated_bytes_per_accepted"] / 1000
                        for r in seq
                        if r["estimated_bytes_per_accepted"] is not None
                    ]
                ),
                conditional_latency_ms=np.mean(
                    [
                        r["conditional_coverage_ms"]
                        for r in seq
                        if r["conditional_coverage_ms"] is not None
                    ]
                ),
                planning_ms_mean=np.mean([r["planning_ms_mean"] for r in seq]),
                mean_mirror_fraction=np.mean([r["mirror"] / r["horizon"] for r in seq]),
                resource_violations=sum(
                    r["mirror"] > int(0.1 * r["horizon"])
                    or any(a > b for a, b in zip(r["site_spent"], r["site_caps"]))
                    for r in seq
                ),
            )
        )
        for h in (120, 480):
            seq = [
                r for r in rows if r["family"] == f and r["case"] == "abrupt" and r["horizon"] == h
            ]
            rec = [r["recovery"][0] for r in seq]
            recovery.append(
                dict(
                    family=f,
                    horizon=h,
                    first_success_event_rate=np.mean([not a["censored"] for a in rec]),
                    restricted_mean_rounds=np.mean(
                        [
                            a["first_success"]
                            if a["first_success"] is not None
                            else a["observed_horizon"]
                            for a in rec
                        ]
                    ),
                    followup=h // 3,
                )
            )
    table(local / "analysis/resources.csv", resource)
    table(local / "analysis/recovery.csv", recovery)
    power = []
    for sd in (3.0, 5.0, 8.0, 10.0, 15.0):
        for effect in (2.0, 3.0, 5.0):
            n = positive_power_blocks(sd, effect)
            power.append(
                dict(
                    sd_block_pp=sd,
                    detect_difference_pp=effect,
                    alpha=0.05,
                    power=0.8,
                    blocks=n,
                    rounds_two_methods_H120=240 * n,
                )
            )
    table(local / "analysis/power_sensitivity.csv", power)
    if verified is not None:
        quality = []
        for version in ("v061", "v070"):
            for p in sorted((verified / version).rglob("plan.json")):
                plan = json.loads(p.read_text())
                for seed in plan["seeds"]:
                    for mode in plan["modes"]:
                        last = sorted((p.parent / f"{seed}_{mode}").glob("round-*.json"))[-1]
                        row = json.loads(last.read_text())
                        quality.append(
                            dict(
                                version=version,
                                series=p.parent.name,
                                seed=seed,
                                policy=mode,
                                validation_loss=row["validation"][0],
                                validation_accuracy=row["validation"][1],
                            )
                        )
        table(evidence / "historical/validation_quality.csv", quality, latex=False)
    write_json(
        local / "analysis/decision.json",
        dict(
            primary_mean_pp=stats["primary"]["mean"],
            primary_ci95_pp=stats["primary"]["ci_t"],
            practical_margin_pp=3.0,
            candidate=main,
            baseline=baseline,
            passes_practical_gate=stats["primary"]["ci_t"][0] > 3.0,
            no_resource_violation=not any(r["resource_violations"] for r in resource),
            full_method_better_than_ablations=ablations,
        ),
    )


def atlas_sensitivity(evidence):
    """Additional historical sensitivity, not an independent primary test."""
    from action_local import episode
    from experiment import panels
    from model import SLA, Settings

    choice = json.loads((evidence / "local/tuning/selection.json").read_text())
    methods = {name: Settings(**v["settings"]) for name, v in choice["chosen"].items()}
    tensors = panels(ROOT / "experiments/collector_v3/data/atlas", "test")
    old = SLA.copy()
    SLA[:] = [80.0, 130.0, 200.0]
    spec = dict(mirror_fraction=0.25)
    rows = []
    for panel, values in enumerate(tensors):
        h, n, _ = values.shape
        rng = np.random.default_rng(173000 + panel)
        roster = np.stack([rng.choice(n, 2, replace=False) for _ in range(h)])
        classes = np.resize(np.arange(3), h)
        rng.shuffle(classes)
        digest = sha256()
        for arr in (values, roster, classes):
            digest.update(np.ascontiguousarray(arr).tobytes())
        w = dict(
            values=values,
            roster=roster,
            classes=classes,
            extra=np.zeros((h, 10, 4)),
            switches=[],
            sha256=digest.hexdigest(),
        )
        for family, s in methods.items():
            r = episode(spec, s, w, 0.2, 173000 + panel, keep_trace=True)
            rows.append(dict(panel=panel, month_block=panel // 2, family=family, **r))
    SLA[:] = old
    output = evidence / "local/atlas_sensitivity"
    output.mkdir(exist_ok=False)
    with (output / "episodes.jsonl").open("x") as f:
        for r in rows:
            f.write(json.dumps(r, allow_nan=False) + "\n")
    table(
        output / "summary.csv",
        [
            dict(
                family=family,
                accepted_pct=100 * np.mean([r["fraction"] for r in rows if r["family"] == family]),
            )
            for family in methods
        ],
    )
    write_json(
        output / "scope.json",
        dict(
            historical=True,
            confirmatory=False,
            retuned=False,
            population=int(tensors.shape[2]),
            panels=len(tensors),
            month_blocks=len(tensors) // 2,
            horizon=int(tensors.shape[1]),
            windows_ms=[80, 130, 200],
            mirror_fraction=0.25,
            quota_fraction=0.2,
            site_cap_rotation="seed modulo 4; identical across methods",
            caution="Additional sensitivity after the primary study. Unchanged RIPE Atlas ICMP matrices, not proof-service/TCP outcomes. Two panels within month are correlated. No primary p-value.",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--verified", type=Path)
    parser.add_argument("--atlas", action="store_true")
    args = parser.parse_args()
    build(args.evidence, args.verified)
    if args.atlas:
        atlas_sensitivity(args.evidence)
