"""Render the tight-limit comparison from released evidence."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


VISUALS = {
    'exact_pd': ('OCP + PD‑LinUCB', '#12685d', 'P'),
    'edf': ('EDF', '#758292', 'o'),
    'rtdeepiot': ('RTDeepIoT', '#aa573d', 'd'),
    'cp_sat': ('CP‑SAT', '#6a5392', '^'),
}


def plot(data, output):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'text.color': '#263743',
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, panels = plt.subplots(1, 2, layout='constrained', figsize=(8.9, 3.65), sharey=True)
    for ax, label, title in zip(panels, ('tcp', 'replay'), ('Прямой TCP', 'Повтор TCP‑исходов'), strict=True):
        group = data['groups'][f'{label}_6000000']['summary']
        for key, (name, shade, marker) in VISUALS.items():
            value = group[key]
            ax.scatter(value['bytes']/1e6, 100*value['done']/value['requests'], label=name, color=shade,
                       marker=marker, s=87, edgecolor='white', linewidth=.8, zorder=3)
        ax.set_title(f'{title} · {group["exact_pd"]["episodes"]} парных трасс', loc='left', fontweight='bold')
        ax.set_xlabel('Оплаченный трафик за эпизод, МБ')
        ax.set_ylim(top=101.2)
        ax.grid(axis='both', color='#dce6ee', linewidth=.65)
    panels[0].set_ylabel('Готово к сроку, %')
    handles, labels = panels[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=len(VISUALS), frameon=False)
    fig.suptitle('Завершение проверяемых задач при лимите 6 МБ', x=.03, ha='left', fontweight='bold')
    fig.savefig(output, dpi=190)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('effects', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    plot(json.loads(args.effects.read_text()), args.output)
