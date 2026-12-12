"""Draw the paired TCP comparisons with trace-level intervals."""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from experiments.final_edge.render import NAMES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    opt = parser.parse_args()
    with gzip.open(opt.directory/'effects.json.gz','rt',encoding='utf-8') as stream:
        study = json.load(stream)
    diffs = study['tcp']['differences']
    methods = sorted(diffs,key=lambda m: diffs[m]['pp']['diff'])
    candidate = NAMES[study['selection']['selected']]
    figure, axes = plt.subplots(1,2,sharey=True,figsize=(10.5,5.1),layout='constrained')
    styles = {'pp': 'Δ покрытия, п. п.', 'mb': 'Δ прикладного трафика, МБ'}
    for ax, metric in zip(axes,('pp','mb'),strict=True):
        ax.axvline(0,color='#737373',linewidth=.9,linestyle='--',zorder=1)
        for i,key in enumerate(methods):
            r = diffs[key][metric]
            significant = diffs[key]['pp']['holm'] < .05 and diffs[key]['pp']['ci'][0] > 0
            colour = '#00557a' if significant else '#5e6770'
            center, (lo,hi) = r['diff'],r['ci']
            ax.hlines(i,lo,hi,color=colour,linewidth=1.6)
            ax.scatter(center,i,color=colour,s=18,zorder=3)
        ax.set_yticks(range(len(methods)),[NAMES[key] for key in methods],fontsize=9)
        ax.set_xlabel(styles[metric])
        ax.grid(axis='y',color='#ededed')
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(axis='y',length=0)
    axes[0].invert_yaxis()
    figure.suptitle(f'{candidate} на 12 независимых TCP‑трассах',x=.025,ha='left')
    figure.savefig(opt.directory/'tcp-effects.png',dpi=180,facecolor='white')
    plt.close(figure)


if __name__ == '__main__':
    main()
