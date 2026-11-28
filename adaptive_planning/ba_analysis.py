"""Block-level BA comparison; delivered bytes, service deficit and matched models."""
import csv
import json
import math
from pathlib import Path
import statistics as st


from .ba_experiment import dump


def write_csv(path,rows):
    if not rows:return
    names=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=names);writer.writeheader()
        for r in rows:writer.writerow({k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in r.items()})


def summarize(root):
    root=Path(root);plan=json.loads((root/'plan.json').read_text())
    episodes=[];bykey={};matches=[];audits=[]
    for f in sorted((root/'runs').glob('*/summary.json')):
        r=json.loads(f.read_text());episodes.append(r)
        rows=[json.loads(x) for x in (f.parent/'rounds.jsonl').read_text().splitlines()]
        ledger=json.loads((f.parent/'ledger_audit.json').read_text())
        assert sum(x['app_bytes'] for x in rows)==r['app_bytes']==ledger['spent']
        assert r['app_bytes']<=r['byte_budget'] and ledger['reserved']==0
        # FL bytes are exact in the sender meter and durable ledger. A failed
        # HTTPS send makes only the separately reported control count a lower bound.
        assert all(not x['reference_verified'] or not (not x['accepted'] and x['before_sha256']!=x['after_sha256']) for x in rows)
        audits.append(dict(episode=f.parent.name,rounds=len(rows),ledger_exact=True,remaining=r['byte_budget']-r['app_bytes'],
            https_uncertain_sends=sum(x['https_uncertain_sends'] for x in rows)))
        bykey[r['seed'],r['partition'],r['mode'],r['policy']]=(r,rows)
    expected=len(plan['jobs'])
    groups=[];paired=[]
    for partition in sorted({r['partition'] for r in episodes}):
        for policy in sorted({r['policy'] for r in episodes}):
            rs=[r for r in episodes if r['policy']==policy and r['partition']==partition]
            groups.append(dict(partition=partition,policy=policy,blocks=len(rs),
                **{k:st.mean(r[k] for r in rs if r[k] is not None) if any(r[k] is not None for r in rs) else None for k in
                   ('acceptance','app_bytes','bytes_per_accepted','full_wall_s','cpu_s','q_min','q_range','service_deficit','cohort_tv',
                    'certified_uniform_tv','test_accuracy','test_loss','budget_censored_rounds')},
                budget_utilization=st.mean(r['app_bytes']/r['byte_budget'] for r in rs)))
    baselines=[p for p in plan.get('policies',[]) if p!='BA_PD']
    if plan['kind'] in ('comparison','confirmation'):
        for partition in ('iid','non_iid'):
            for baseline in baselines:
                diffs=[]
                for seed in plan['seeds']:
                    key=(seed,partition,plan['mode'])
                    if (*key,'BA_PD') not in bykey or (*key,baseline) not in bykey:continue
                    ba,ba_rows=bykey[*key,'BA_PD'];other,other_rows=bykey[*key,baseline]
                    assert [r['selected'] for r in ba_rows]==[r['selected'] for r in other_rows]
                    diffs.append(dict(seed=seed,q_min=ba['q_min']-other['q_min'],acceptance=ba['acceptance']-other['acceptance'],
                        deficit=ba['service_deficit']-other['service_deficit'],accuracy=ba['test_accuracy']-other['test_accuracy']))
                    # Identical admissible budget prefix, and identical number of accepted model steps.
                    cap=min(ba['app_bytes'],other['app_bytes'])
                    def under(rows):
                        valid=[r for r in rows if r['ledger']['spent']<=cap]
                        return valid[-1] if valid else None
                    m=min(ba['accepted'],other['accepted'])
                    left=under(ba_rows);right=under(other_rows)
                    bacc=[r for r in ba_rows if r['accepted']];oacc=[r for r in other_rows if r['accepted']]
                    matches.append(dict(seed=seed,partition=partition,baseline=baseline,common_byte_cap=cap,
                        BA_prefix_spent=left['ledger']['spent'] if left else None,
                        baseline_prefix_spent=right['ledger']['spent'] if right else None,
                        BA_prefix_accuracy=left['test_accuracy'] if left else None,
                        baseline_prefix_accuracy=right['test_accuracy'] if right else None,
                        matched_accepted=m,BA_matched_accuracy=bacc[m-1]['test_accuracy'] if m else None,
                        baseline_matched_accuracy=oacc[m-1]['test_accuracy'] if m else None))
                if diffs:
                    paired.append(dict(partition=partition,baseline=baseline,blocks=len(diffs),
                        q_min_difference=st.mean(r['q_min'] for r in diffs),
                        acceptance_difference=st.mean(r['acceptance'] for r in diffs),
                        deficit_difference=st.mean(r['deficit'] for r in diffs),
                        accuracy_difference=st.mean(r['accuracy'] for r in diffs),raw_block_differences=diffs))
    write_csv(root/'episodes.csv',episodes);write_csv(root/'policies.csv',groups)
    write_csv(root/'paired.csv',paired);write_csv(root/'matched_quality.csv',matches)
    dump(root/'analysis.json',dict(complete=len(episodes)==expected,episodes=len(episodes),expected=expected,
        policies=groups,paired=paired,audits=audits,statistical_unit='seed block; IID/non-IID reuse OCP draws'))
    if plan['kind'] in ('comparison','confirmation') and len(episodes)==expected:
        checks=[]
        for baseline in baselines:
            a=next(x for x in groups if x['partition']=='non_iid' and x['policy']=='BA_PD')
            b=next(x for x in groups if x['partition']=='non_iid' and x['policy']==baseline)
            reduction=(b['service_deficit']-a['service_deficit'])/b['service_deficit'] if b['service_deficit']>0 else 0.
            gap=a['q_min']-b['q_min'];through=a['acceptance']-b['acceptance']
            no_harm=through>=-.03 and a['test_accuracy']-b['test_accuracy']>=-.02
            p=next(x for x in paired if x['partition']=='non_iid' and x['baseline']==baseline)
            positive_blocks=sum(x['q_min']>0 or x['deficit']<0 for x in p['raw_block_differences'])
            checks.append(dict(baseline=baseline,q_min_gain_pp=100*gap,deficit_reduction=reduction,
                throughput_gain_pp=100*through,no_material_harm=no_harm,positive_blocks=positive_blocks,
                passed=(gap>=.05 or reduction>=.2) and no_harm and positive_blocks>=math.ceil(2*p['blocks']/3)))
        decision=dict(cloud_pilot='GO' if all(x['passed'] for x in checks) else 'NO-GO',checks=checks,
            criterion='Primary: non-IID conditional-success floor +5pp or net-deficit -20%; throughput >= -3pp, accuracy >= -2pp; >=2/3 blocks',
            scope='Exploratory gate, not a confirmed superiority claim',
            bandit_needed=next((x['passed'] for x in checks if x['baseline']=='BA_greedy'),None))
        dump(root/'decision.json',decision)
    return dict(complete=len(episodes)==expected,episodes=len(episodes),expected=expected)
