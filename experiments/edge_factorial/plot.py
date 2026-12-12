"""Draw the measured budget/reliability surfaces and paired coverage effects."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from experiments.edge_factorial.analyse import NAMES, read
from experiments.edge_factorial.run import PLAN


MODE = dict(stable='Стабильная', sporadic='Спорадические отказы', correlated='Длительные отказы')
METRIC = dict(coverage='Покрытие, %', loss='Test log loss', mb='Оплаченный трафик, МБ')
COLORS = dict(legacy16='#6b7280', exact_pd='#9d5a41', pooled_point='#3463a4', switch='#812e87', lean='#007262',
              memory='#577500', edf='#1b1b1b', cp_sat='#d24b55', resolving='#167296', fedcompass='#a67b0a')
MARKERS = dict(legacy16='x', exact_pd='+', pooled_point='1', switch='s', lean='o',
               memory='*', edf='.', cp_sat='D', resolving='^', fedcompass='v')


def plot_surface(plan, series, path):
    budgets, modes = plan['budgets'], plan['modes']
    mb = np.array(budgets)/1e6
    fig, grid = plt.subplots(3, 3, figsize=(12, 8.8), sharex=True, sharey='row', layout='constrained')
    by_cell = {(r['policy'], r['budget'], r['mode']): r['metrics'] for r in series['cells']}
    for row, metric in enumerate(METRIC):
        for col, mode in enumerate(modes):
            ax = grid[row, col]
            for policy in series['panel']:
                y, lo, hi = np.array([by_cell[policy, b, mode][metric] for b in budgets]).T
                factor = 100 if metric == 'coverage' else 1
                selected = policy == series['profile']
                ax.plot(mb, y*factor, color=COLORS[policy], marker=MARKERS[policy], label=NAMES[policy],
                        linewidth=2.6 if selected else 1.05, alpha=1 if selected else .79,
                        linestyle='--' if policy in plan['controls'] else '-')
                if selected:
                    ax.fill_between(mb, lo*factor, hi*factor, color=COLORS[policy], alpha=.13)
            ax.grid(alpha=.21)
            if row == 0:
                ax.set_title(MODE[mode], fontsize=11, weight='bold')
                ax.set_ylim(0, 100)
            if col == 0:
                ax.set_ylabel(METRIC[metric])
            if row == 2:
                ax.set_xticks(mb, [f'{b:g}'.replace('.', ',') for b in mb])
                ax.set_xlabel('Доступный бюджет, МБ')
    handles, labels = grid[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=5, frameon=False, fontsize=9)
    fig.savefig(path, dpi=165, facecolor='white')
    plt.close(fig)


def plot_paired(plan, series, path):
    policies = plan['controls']
    candidate = series['primary']
    positions = np.arange(len(policies))
    fig, ax = plt.subplots(figsize=(8.6, 3.9), layout='constrained')
    for shift, (mode, label) in zip((-.24, 0., .24), MODE.items(), strict=True):
        center, low, high = (100*np.array([
            series['paired'][candidate][method]['by_mode'][mode]['coverage'] for method in policies])).T
        ax.errorbar(center, positions+shift, xerr=(center-low, high-center), fmt='o', label=label, capsize=3)
    ax.axvline(0, color='#232323', linewidth=.8)
    ax.grid(axis='x', alpha=.22)
    ax.set_yticks(positions, [NAMES[m] for m in policies])
    ax.invert_yaxis()
    ax.set_xlabel(f'{NAMES[candidate]} − соперник, п. п. покрытия и 95% ДИ')
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=3, frameon=False, fontsize=9)
    fig.savefig(path, dpi=165, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(PLAN.read_text())
    series = read(args.out/'analysis.json')
    plot_surface(plan, series, args.out/'budget-reliability.png')
    plot_paired(plan, series, args.out/'paired-coverage.png')


if __name__ == '__main__':
    main()
