"""Rebuild compact Russian LaTeX tables from archived full-precision CSV files."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "evidence/local/analysis"
OUT = ROOT / "evidence/paper_tables"
LABELS = {
    "joint": "Joint",
    "legacy_lp_mean": "Legacy LP Mean",
    "matched_recent": "Matched Recent",
    "article_pd": "Article PD",
    "joint_eligible": "Joint eligible",
    "action_ensemble_dp": "Ансамбль + DP",
    "action_ensemble_pd": "Ансамбль + PD",
    "action_ensemble_lp": "Ансамбль + LP",
    "action_oful": "Completed OFUL",
    "no_exploration": "Без inverse-gap exploration",
    "no_survival": "Без survival",
    "long_only": "Только длинный эксперт",
    "no_dual": "Без ресурсных цен",
    "no_roster": "Без roster",
    "matched_pd": "DP заменён на PD",
}


def emit(name, caption, header, rows):
    text = [
        r"\begin{table}[htbp]",
        r"\centering",
        "\\caption{" + caption + "}",
        r"\begin{tabular}{l" + "r" * (len(header) - 1) + "}",
        r"\hline",
        " & ".join(header) + r" \\",
        r"\hline",
    ]
    text.extend(" & ".join(row) + r" \\" for row in rows)
    text.extend([r"\hline", r"\end{tabular}", r"\end{table}"])
    (OUT / name).write_text("\n".join(text) + "\n")


def main():
    OUT.mkdir(exist_ok=True)
    summaries = {r["family"]: r for r in csv.DictReader((ANALYSIS / "summary.csv").open())}
    order = list(LABELS)[:9]
    rows = []
    for name in order:
        r = summaries[name]
        effect = float(r["versus_baseline_pp"])
        ci = (
            f"[{float(r['ci95_low_pp']):.3f}; {float(r['ci95_high_pp']):.3f}]"
            if name != "legacy_lp_mean"
            else "---"
        )
        rows.append([LABELS[name], f"{float(r['accepted_pct']):.3f}", f"{effect:+.3f}", ci])
    emit(
        "primary.tex",
        "Отложенная локальная проверка: 24 независимых seed-блока, равный вес 24 ячеек",
        ["Метод", r"Accepted, \%", r"Разность, п.п.", r"95\% CI"],
        rows,
    )
    rows = []
    for r in csv.DictReader((ANALYSIS / "ablations.csv").open()):
        ci = f"[{float(r['ci95_low_pp']):.3f}; {float(r['ci95_high_pp']):.3f}]"
        rows.append(
            [
                LABELS[r["control"]],
                f"{float(r['full_minus_control_pp']):+.3f}",
                ci,
                f"{float(r['holm_p']):.4f}",
            ]
        )
    emit(
        "ablations.tex",
        "Полный метод минус абляция; интервалы точечные, p скорректированы Holm",
        ["Абляция", "Разность, п.п.", r"95\% CI", "Holm p"],
        rows,
    )


if __name__ == "__main__":
    main()
