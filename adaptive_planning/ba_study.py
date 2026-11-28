"""Frozen local/Timeweb BA study. Planning is free of remote execution."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import time
import zipfile

from .ba_experiment import PROFILES,dump,run_episode,sources
from .ba_pd_linucb import POLICIES
from .paths import ROOT


def fingerprint(plan):
    return sha256(json.dumps({k:v for k,v in plan.items() if k!='plan_sha256'},sort_keys=True,separators=(',',':')).encode()).hexdigest()


def save_plan(out,plan):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    plan['source_sha256']=sources();plan['plan_sha256']=fingerprint(plan)
    dump(out/'plan.json',plan)
    with zipfile.ZipFile(out/'source_snapshot.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for name in plan['source_sha256']:archive.write(ROOT/name,name)
    return plan


def base_config(hidden,horizon,budget,family='P'):
    return dict(hidden=hidden,horizon=horizon,byte_budget=budget,family=family,
        learning_rate=.5*64/hidden,rho=.7,V=4.,alpha=.25,eta=.15)


def calibration_plan(out,refined=False):
    jobs=[];rng=random.Random(931128)
    for hidden in ((512,) if refined else (256,512)):
        for mode in (0,1):
            order=list(PROFILES);rng.shuffle(order)
            for action in order:
                jobs.append(dict(name=f'h{hidden}_m{mode}_{action}',policy='reactive',seed=931001,
                    partition='non_iid',mode=mode,forced=action,config=base_config(hidden,6 if refined else 8,1_000_000_000)))
    return save_plan(out,dict(kind='calibration',jobs=jobs,profiles=PROFILES,
        preregistered_ranges=dict(slow_MBps=[.6,1.2],ordinary_MBps=[2.,4.],other_MBps=8.,delay_ms=[5,25],
            transient_worker_probability=.25,transient_worker_s=[.12,.35],transient_edge_probability=.2,transient_edge_s=[.12,.4]),
        selection_rule='512 if summed child peak RSS below 1.4GiB, otherwise 256; no BA scores enter selection',
        comparison_budget_ratio=.85,comparison_rho=.7,comparison_alpha=.25,
        comparison_primary='non-IID minimum conditional success +5pp or deficit -20% beyond all controls, with throughput >=-3pp and accuracy >=-2pp'))


def calibrated_prior(root,hidden):
    rows=[];cost=[]
    for d in sorted((Path(root)/'runs').iterdir()):
        if not (d/'summary.json').exists():continue
        settings=json.loads((d/'settings.json').read_text())
        if settings['config']['hidden']!=hidden:continue
        for line in (d/'rounds.jsonl').read_text().splitlines():
            r=json.loads(line)
            if r['action'] is None or r['budget_censored']:continue
            rows.append(dict(selected=r['selected'],context=r['mode'],action=r['action'],accepted=r['accepted'],
                bytes=r['app_bytes'],seconds=r['full_wall_s']))
            if r['action']=='repair' and r['mode']==1:cost.append(r['app_bytes'])
    if not rows or not cost:raise ValueError('Complete fixed-profile calibration required')
    return rows,sum(cost)/len(cost)


def comparison_plan(out,calibration,*,cloud=False,placement=None,cloud_control='reactive'):
    calibration=Path(calibration)
    summaries=[json.loads(f.read_text()) for f in (calibration/'runs').glob('*/summary.json')]
    calibration_plan_data=json.loads((calibration/'plan.json').read_text())
    if len(summaries)!=len(calibration_plan_data['jobs']):raise ValueError('All fixed-profile calibration episodes required')
    peak=max(r['peak_children_rss_bytes'] for r in summaries)
    sizes=sorted({j['config']['hidden'] for j in calibration_plan_data['jobs']})
    hidden=max(sizes) if peak<1.4*1024**3 else min(sizes)
    prior,cost=calibrated_prior(calibration,hidden)
    horizon=60 if cloud else 16;seeds=[933101,933102] if cloud else [932101,932102,932103]
    if cloud_control not in ('reactive','LP'):raise ValueError('Invalid strong cloud control')
    policies=['BA_PD','PD','BA_greedy',cloud_control] if cloud else list(POLICIES)
    partitions=['non_iid'] if cloud else ['iid','non_iid']
    config=base_config(hidden,horizon,int(.85*cost*horizon))
    place=None
    if placement:
        place=json.loads(Path(placement).read_text())
        config['control']=place['control']
    jobs=[];rng=random.Random(931129)
    for seed in seeds:
        for partition in partitions:
            order=policies.copy();rng.shuffle(order)
            for p in order:jobs.append(dict(name=f'{seed}_{partition}_{p}',policy=p,seed=seed,partition=partition,mode=1,config=config))
    return save_plan(out,dict(kind='comparison',jobs=jobs,prior=prior,mode=1,seeds=seeds,profiles=PROFILES,
        calibration_plan_sha256=json.loads((calibration/'plan.json').read_text())['plan_sha256'],
        calibration_source_sha256=json.loads((calibration/'plan.json').read_text())['source_sha256'],
        policies=policies,cloud=cloud,placement=place,
        primary='non-IID minimum conditional success +5pp or deficit -20% beyond all controls; throughput >=-3pp, accuracy >=-2pp',
        no_hyperparameter_search=True))


def run(out,resume=False,max_minutes=None):
    out=Path(out);plan=json.loads((out/'plan.json').read_text())
    if fingerprint(plan)!=plan.get('plan_sha256') or plan['source_sha256']!=sources():raise ValueError('Frozen plan or sources changed')
    stop=out/'STOP'
    if resume and stop.exists():stop.unlink()
    start=time.perf_counter()
    for job in plan['jobs']:
        if stop.exists() or max_minutes is not None and time.perf_counter()-start>=max_minutes*60:break
        result=run_episode(job['config'],out/'runs'/job['name'],policy=job['policy'],seed=job['seed'],partition=job['partition'],
            mode=job['mode'],prior=plan.get('prior',()),forced=job.get('forced'),placement=plan.get('placement'),stop_file=stop)
        print(json.dumps(dict(job=job['name'],**{k:result[k] for k in ('accepted','app_bytes','q_min','service_deficit','test_accuracy') if k in result},
            interrupted=result.get('interrupted',False))),flush=True)
        if result.get('interrupted'):break
    from .ba_analysis import summarize
    return summarize(out)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    c=sub.add_parser('calibration-plan');c.add_argument('--out',required=True,type=Path);c.add_argument('--refined',action='store_true')
    c=sub.add_parser('plan');c.add_argument('--out',required=True,type=Path);c.add_argument('--calibration',required=True,type=Path)
    c.add_argument('--cloud',action='store_true');c.add_argument('--placement',type=Path)
    c=sub.add_parser('run');c.add_argument('--out',required=True,type=Path);c.add_argument('--resume',action='store_true')
    c.add_argument('--max-minutes',type=float)
    c=sub.add_parser('summarize');c.add_argument('--out',required=True,type=Path)
    c=sub.add_parser('stop');c.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    if args.action=='calibration-plan':result=calibration_plan(args.out,args.refined)
    elif args.action=='plan':result=comparison_plan(args.out,args.calibration,cloud=args.cloud,placement=args.placement)
    elif args.action=='run':result=run(args.out,args.resume,args.max_minutes)
    elif args.action=='stop':(args.out/'STOP').touch();result={'stop_requested':True}
    else:
        from .ba_analysis import summarize
        result=summarize(args.out)
    if args.action not in ('calibration-plan','plan'):print(json.dumps(result,ensure_ascii=False),flush=True)
    else:print(json.dumps(dict(plan_sha256=result['plan_sha256'],jobs=len(result['jobs']))))
    if args.action in ('run','summarize') and not result.get('complete',False):raise SystemExit(2)


if __name__=='__main__':main()
