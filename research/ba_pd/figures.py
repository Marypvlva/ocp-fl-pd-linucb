"""Рисунки и дополнительные таблицы из сохранённого сравнения BA."""
import argparse
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import statistics as st

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def table(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rows=[];episodes=[];raw={};actions=defaultdict(Counter)
    for f in sorted((a.data/'runs').glob('*/summary.json')):
        s=json.loads(f.read_text());episodes.append(s)
        rr=[json.loads(x) for x in (f.parent/'rounds.jsonl').read_text().splitlines()]
        raw[s['seed'],s['partition'],s['policy']]=rr;rows.extend(rr)
        actions[s['policy']].update(str(x['action']) for x in rr)
    methods=['BA_PD','PD','BA_greedy','reactive','LP']
    labels=['BA-PD','PD','BA-greedy','Восстановление','LP']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
        'axes.spines.right':False,'svg.fonttype':'none'})
    def save(fig,name):
        for suffix in ('png','svg'):fig.savefig(a.out/f'{name}.{suffix}',dpi=180,bbox_inches='tight')
        svg=a.out/f'{name}.svg'
        svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
        plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4.7),layout='constrained')
    for ax,field,title in zip(axes,('acceptance','q_min','utilization'),
        ('Принятые полные составы','Минимальная успешность приглашения','Использованный фактический B')):
        for i,m in enumerate(methods):
            rr=sorted([r for r in episodes if r['partition']=='non_iid' and r['policy']==m],key=lambda r:r['seed'])
            values=[100*(r['app_bytes']/r['byte_budget'] if field=='utilization' else r[field]) for r in rr]
            ax.bar(i,st.mean(values),color='#357e86' if m=='BA_PD' else '#b5bec7',width=.65)
            ax.scatter(np.array([i]*len(values))+np.linspace(-.14,.14,len(values)),values,color='#27323c',s=18,zorder=3)
        ax.set_xticks(range(5),labels,rotation=25,ha='right');ax.set(title=title,ylabel='%',ylim=(0,104))
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[1].axhline(70,ls='--',color='#b18137',lw=1)
    fig.suptitle('Независимая non-IID серия: 3 парных блока × 16 возможностей на метод',fontsize=13)
    fig.supxlabel('Точки — seed-блоки. Нулевой net-дефицит достигнут всеми методами; преимущества BA не обнаружено.',fontsize=9)
    save(fig,'comparison_non_iid')

    fig,axes=plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
    for ax,part,title in zip(axes,('iid','non_iid'),('IID','Non-IID')):
        for i,method in enumerate(('BA_PD','reactive')):
            for seed,color in zip((932101,932102,932103),('#276f89','#a77932','#806193')):
                rr=raw[seed,part,method];accepted=[r for r in rr if r['accepted']]
                ax.plot(range(1,len(accepted)+1),[r['test_accuracy']*100 for r in accepted],
                    '-' if i==0 else '--',color=color,lw=1.3,label=f'{seed}: '+('BA' if i==0 else 'восстановление'))
        ax.set(title=title,xlabel='Число принятых обновлений',ylabel='Точность на тестовой выборке, %',ylim=(0,100))
        ax.grid(alpha=.2)
    axes[1].legend(frameon=False,fontsize=8,loc='lower right')
    fig.suptitle('Качество при одинаковом числе принятых шагов: траектории могут различаться',fontsize=13)
    fig.supxlabel('PD, BA-greedy и LP дают те же основные результаты, что BA. Дополнительный шаг не обязан улучшать test.',fontsize=8)
    save(fig,'quality_by_accepted')

    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for seed,color in zip((932101,932102,932103),('#276f89','#a77932','#806193')):
        rr=raw[seed,'non_iid','BA_PD'];t=[r['round'] for r in rr]
        axes[0].plot(t,[sum(r['controller']['deficit']) for r in rr],'-o',ms=3,color=color,label=str(seed))
        net=[]
        for r in rr:
            n=np.array(r['controller']['invited']);s=np.array(r['controller']['served'])
            net.append(float(np.maximum(0,.7*n-s).sum()))
        axes[1].plot(t,net,'-o',ms=3,color=color,label=str(seed))
    for ax,title in zip(axes,('Сумма отражённых очередей Z','Текущий net-дефицит Σ[ρN−A]₊')):
        ax.set(title=title,xlabel='Сертифицированный раунд',ylabel='Клиентские участия',ylim=(-.05,None));ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=8)
    fig.suptitle('Очередь и конечное невыполнение обслуживания — разные величины',fontsize=13)
    save(fig,'queues_and_deficit')

    # Fixed common budget levels avoid a few endpoint header bytes choosing the last model.
    fixed=[]
    for key,rr in raw.items():
        budget=rr[-1]['ledger']['limit']
        for fraction in (.25,.5,.75):
            cap=int(budget*fraction);valid=[r for r in rr if r['ledger']['spent']<=cap]
            r=valid[-1] if valid else None
            fixed.append(dict(seed=key[0],partition=key[1],policy=key[2],fraction=fraction,byte_cap=cap,
                actual_prefix_bytes=r['ledger']['spent'] if r else 0,test_accuracy=r['test_accuracy'] if r else None))
    table(a.out/'fixed_budget_prefixes.csv',fixed)
    table(a.out/'action_counts.csv',[dict(policy=m,economy=actions[m]['economy'],repair=actions[m]['repair'],
        reserve=actions[m]['reserve'],no_send=actions[m]['None']) for m in methods])
    print('Готовы три рисунка и дополнительные диагностические таблицы.')


if __name__=='__main__':main()
