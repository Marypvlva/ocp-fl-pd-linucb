"""Generate paired architecture, network-budget and sensitivity figures."""

import argparse
from io import StringIO
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from experiments.edge_architecture.analyse import LABELS, read


NAMES = ['lean', 'pooled_point', 'switch']
NETWORK = {'stable': 'Стабильная связь', 'sporadic': 'Периодические сбои', 'correlated': 'Длительные отключения'}
COLORS = {'lean': '#007566', 'pooled_point': '#2c64a6', 'switch': '#82367f',
          'cp_sat': '#b75c18', 'edf': '#252525'}


def save(fig, path):
    svg = StringIO()
    fig.savefig(svg, format='svg', metadata={'Date': None})
    path.with_suffix('.svg').write_text('\n'.join(line.rstrip() for line in svg.getvalue().splitlines())+'\n',
                                        encoding='utf-8')
    fig.savefig(path.with_suffix('.png'), dpi=154)
    plt.close(fig)


def budget_panel(summary, path):
    fig, grid = plt.subplots(3, 3, figsize=(11.4, 8.3), sharex=True, sharey='row', layout='constrained')
    groups = summary['by_cell']
    winner = summary['decision']['selected']
    for i, (metric, label, factor) in enumerate((
        ('coverage', 'Покрытие, %', 100), ('loss', 'Test log loss', 1), ('mb', 'Оплаченные МБ', 1),
    )):
        for j, (mode, title) in enumerate(NETWORK.items()):
            ax = grid[i, j]
            for method in NAMES:
                rows = sorted([r for r in groups if (r['suite'], r['policy'], r['mode'])
                               == ('architecture', method, mode)], key=lambda r: r['budget'])
                x = [r['budget']/1e6 for r in rows]
                y, lo, hi = np.array([r['estimates'][metric] for r in rows]).T*factor
                ax.plot(x, y, marker='o', label=LABELS[method], color=COLORS[method],
                        lw=2.6 if method == winner else 1.45)
                if method == winner:
                    ax.fill_between(x, lo, hi, color=COLORS[method], alpha=.13)
            if i == 0:
                ax.set_title(title, fontsize=11, weight='bold')
                ax.set_ylim(0, 100)
            if j == 0:
                ax.set_ylabel(label)
            if i == 2:
                ax.set_xlabel('Доступные МБ')
                ax.set_xticks([.6, .95, 1.85], ['0,60', '0,95', '1,85'])
            ax.grid(alpha=.22)
    handles, labels = grid[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=3, frameon=False)
    save(fig, path)


def paired_panel(summary, path):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), layout='constrained')
    groups = [('natural', 'Основные трассы'), ('scarce', 'Дефицит'), ('stress', 'Стресс')]
    colors = ['#2c64a6', '#d0712a', '#007566']
    tests = summary['architecture_tests']
    for shift, (name, label), color in zip((-.23, 0., .23), groups, colors, strict=True):
        mids, lo, hi = np.array([v[name]['ci95']['coverage'] for v in tests.values()]).T*100
        positions = np.arange(len(tests))+shift
        axes[0].errorbar(mids, positions, xerr=(mids-lo, hi-mids), fmt='o', capsize=3, color=color, label=label)
    axes[0].set_title('Сравнение архитектур', weight='bold')
    axes[0].set_yticks(range(len(tests)), [f'{LABELS[a]} − {LABELS[b]}' for a, b in (k.split('-') for k in tests)])
    winner = summary['decision']['selected']
    external = {k.split('-', 1)[1]: v for k, v in summary['external_tests'].items() if k.startswith(winner+'-')}
    for shift, (name, label), color in zip((-.16, .16), [groups[0], groups[2]], [colors[0], colors[2]], strict=True):
        mids, lo, hi = np.array([v[name]['ci95']['coverage'] for v in external.values()]).T*100
        positions = np.arange(len(external))+shift
        axes[1].errorbar(mids, positions, xerr=(mids-lo, hi-mids), fmt='o', capsize=3, color=color)
    axes[1].set_yticks(range(len(external)), [LABELS[m] for m in external])
    axes[1].set_title(f'{LABELS[winner]} и внешние методы', weight='bold')
    for ax in axes:
        ax.set_xlabel('Разность покрытия, п. п. и 95% ДИ')
        ax.axvline(0, color='#24282b', lw=.8)
        ax.invert_yaxis()
        ax.grid(axis='x', alpha=.21)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=3, frameon=False)
    save(fig, path)


def scale_panel(bench, path):
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.9), layout='constrained')
    for ax, (metric, label, valid, factor) in zip(axes, [
        ('cpu_ms', 'Медиана CPU на выбор, мс', 'complete', 1.0),
        ('python_peak_bytes', 'Пик аллокаций Python, КиБ', 'memory_complete', 1/1024),
        ('rss_peak_kib', 'Пик RSS процесса, МиБ', 'complete', 1/1024),
    ], strict=True):
        for method in [*NAMES, 'cp_sat', 'edf']:
            x = [2, 8, 16, 32]
            groups = [[r for r in bench if (r['active'], r['policy']) == (n, method)] for n in x]
            y = []
            for group in groups:
                complete = [r[metric]*factor for r in group if r[valid]]
                show = complete and (metric != 'python_peak_bytes' or len(complete) == len(group))
                y.append(np.median(complete) if show else np.nan)
            ax.plot(x, y, marker='o', label=LABELS[method], color=COLORS[method])
        ax.set_xticks(x)
        ax.set_xlabel('Активные заявки')
        ax.set_ylabel(label)
        ax.grid(alpha=.22)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=5, frameon=False)
    save(fig, path)


def sensitivity_panel(summary, path):
    families = {'samples': 'Размер выборки Monte Carlo', 'reserve': 'Множитель резерва',
                'dual': 'Шаг двойственной цены', 'other': 'Абляции механизмов'}
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 5.3), layout='constrained')
    rows = [r for r in summary['sensitivity'] if r['group'] == 'scarce']
    short = {'no-reserve': 'резерв выключен',
             'fixed_24_and_span_4_with_rolling_pace': 'фикс. окно',
             'switching_with_fixed_pace': 'фикс. темп'}
    for family, ax in zip(families, axes, strict=True):
        lines = []
        for m in NAMES:
            for r in rows:
                method, f, *value = r['arm'].split('/')
                key = f if f in families else 'other'
                if (method, key) != (m, family):
                    continue
                suffix = value[0] if value else short[f]
                lines.append((method, suffix, r['delta']['coverage']))
        for i, (method, label, estimate) in enumerate(lines):
            mid, low, high = (100*v for v in estimate)
            ax.errorbar(mid, i, xerr=([mid-low], [high-mid]), fmt='o', capsize=2, color=COLORS[method])
        ax.set_yticks(range(len(lines)), [f'{LABELS[m]} · {v}' for m, v, _ in lines], fontsize=7.5)
        ax.set_title(families[family], fontsize=10, weight='bold')
        ax.set_xlabel('Δ покрытия, п. п.')
        ax.axvline(0, color='#24282b', lw=.8)
        ax.grid(axis='x', alpha=.21)
        ax.invert_yaxis()
    save(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--bench', type=Path, required=True)
    args = parser.parse_args()
    matplotlib.rcParams.update({'svg.fonttype': 'none', 'svg.hashsalt': 'ocp-architecture-study'})
    series = read(args.out/'analysis.json')
    bench = read(args.bench)['rows']
    budget_panel(series, args.out/'budget-curves')
    paired_panel(series, args.out/'paired-coverage')
    scale_panel(bench, args.out/'planner-scale')
    sensitivity_panel(series, args.out/'sensitivity')


if __name__ == '__main__':
    main()
