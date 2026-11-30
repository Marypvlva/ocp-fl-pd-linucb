"""Real TCP/HTTPS BA episodes, shared fixed profiles and resumable round boundaries."""
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import time
import zlib

import numpy as np

from .ba_pd_linucb import BiasAwarePDLinUCB
from . import ba_transport as transport
from .distributed import load_placement
from .distributed_control import Ledger,ControlClient,RemoteBudget,ControlServer
from .ocp_chain import OcpChain
from .ocp_randomness import _verify_bls
from .tcp_runtime import make_model,flatten_model,load_model,RoundResult
from .training import make_workers,Q_SCALE
from .paths import ROOT
from .control_telemetry import process_load


GENESIS=2524608000
PROFILES={
    'economy':dict(deadline=1.4,compute_window=.55,aggregate_window=.35,retry_compute=False,retry_edge=False),
    'repair':dict(deadline=2.4,compute_window=.55,aggregate_window=.35,resume_window=.2,retry_compute=True,retry_edge=True),
    'reserve':dict(deadline=2.4,compute_window=.55,aggregate_window=.8,resume_window=.2,retry_compute=True,retry_edge=False),
}


def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('w') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    temp.replace(path)


def sources():
    paths=list((ROOT/'adaptive_planning').rglob('*.py'))+[ROOT/'contracts/artifacts/OcpfScheduler.json',ROOT/'contracts/OcpfScheduler.sol']
    return {str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def groups_for(partition):
    groups,val,test=make_workers(4)
    if partition=='non_iid':
        X=np.concatenate([x for x,_ in groups]);y=np.concatenate([y for _,y in groups])
        order=np.argsort(y,kind='stable')
        groups=[(X[ix],y[ix]) for ix in np.array_split(order,4)]
    elif partition!='iid':raise ValueError('Unknown data split')
    return groups,val,test


def expected_update(model,groups,selected):
    total=sum(len(groups[i][1]) for i in selected)
    return np.stack([np.rint(model.gradient(*groups[i])*(len(groups[i][1])/total)*Q_SCALE).astype('int64') for i in selected]).sum(axis=0,dtype=np.int64)


def ceremony(chain,seed,t):
    seeds=[sha256(f'ba-pd/v1/{seed}/{t}/{i}'.encode()).digest() for i in range(4)]
    return chain.run_local_ceremony(t,seeds=seeds)


def trace(seed,t,mode):
    # Fixed exogenous stress distribution. No action or selected roster enters it.
    rng=np.random.default_rng(np.random.SeedSequence([seed,t,271193]))
    slow=float(rng.uniform(.6,1.2) if mode else rng.uniform(2.,4.))
    delay=float(rng.uniform(5,25))
    transient=float(rng.uniform(.12,.35)) if rng.random()<.25 else 0.
    edge=float(rng.uniform(.12,.4)) if rng.random()<.2 else 0.
    return dict(w0_MBps=slow,other_MBps=8.,delay_ms=delay,w0_silent_s=transient,e0_silent_s=edge)


def setup_shapes(cluster,shaper,world):
    shaper.configure(dict(rates={**{'*':world['other_MBps']},'w0':world['w0_MBps']},delay_ms=world['delay_ms']))
    specs={name:dict(shape=dict(rates={'*':world['w0_MBps'] if name=='w0' else world['other_MBps']},
        delay_ms=world['delay_ms']),silent_for=world['w0_silent_s'] if name=='w0' else world['e0_silent_s'] if name=='e0' else 0.)
        for name in cluster.peers}
    cluster.configure_roles(specs)


def tls_material(path,coordinator='127.0.0.1'):
    path.mkdir(parents=True,exist_ok=True)
    if (path/'tls.key').exists() and (path/'tls.crt').exists():return
    cnf=path/'tls.cnf'
    cnf.write_text('[req]\ndistinguished_name=dn\nx509_extensions=ext\nprompt=no\n[dn]\nCN=BA research\n[ext]\n'
        f'subjectAltName=IP:127.0.0.1,IP:{coordinator}\nbasicConstraints=critical,CA:TRUE\n')
    subprocess.run(['openssl','req','-x509','-newkey','rsa:2048','-nodes','-days','30','-config',str(cnf),
        '-keyout',str(path/'tls.key'),'-out',str(path/'tls.crt')],check=True,capture_output=True)
    (path/'tls.key').chmod(0o600)


def control_totals(sample):
    return {k:sum(s.get('https_plaintext_cumulative',{}).get(k,0) for s in sample.values())
            for k in ('tx_bytes','rx_bytes','uncertain_partial_sends')}


def recover_model_chain(chain,rows,seed):
    for row in rows:
        ticket=ceremony(chain,seed,row['round'])
        if ticket['selected']!=row['selected'] or ticket['mixed']!=row['certificate']['mixed']:
            raise ValueError('Resume changed an already certified cohort')
        receipt=chain.transact(chain.contract.functions.recordModel(row['round'],bytes.fromhex(row['model_hash'])),operation='model_hash')
        chain.model_blocks[row['round']]=receipt.blockNumber
        chain.model_events.extend(chain._receipt_events(receipt,'ModelRecorded'))


def run_episode(config,directory,*,policy,seed,partition,mode,prior=(),forced=None,placement=None,stop_file=None,round_limit=None):
    """Finish or stop at a committed round. A hard-killed ambiguous frame is never silently replayed."""
    transport.install();transport.install_https()
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    if (directory/'summary.json').exists():return json.loads((directory/'summary.json').read_text())
    starting=time.perf_counter();rows=[];checkpoint_path=directory/'checkpoint.json'
    if (directory/'rounds.jsonl').exists():rows=[json.loads(x) for x in (directory/'rounds.jsonl').read_text().splitlines()]
    checkpoint=json.loads(checkpoint_path.read_text()) if checkpoint_path.exists() else None
    if rows and (not checkpoint or checkpoint['round']!=len(rows)):
        raise ValueError('Incomplete checkpoint: preserve this episode and audit before recovery')
    if checkpoint and checkpoint['rows_sha256']!=sha256((directory/'rounds.jsonl').read_bytes()).hexdigest():
        raise ValueError('Checkpoint/journal digest differs')
    if rows and any(not (directory/f'chain_segment_{r["chain_segment"]:03}.json').exists() for r in rows):
        raise ValueError('Missing settled chain segment: refuse recovery after a hard kill')
    settings=dict(config=config,policy=policy,seed=seed,partition=partition,mode=mode,forced=forced,
        placement=placement,prior_sha256=sha256(json.dumps(prior,sort_keys=True).encode()).hexdigest(),source_sha256=sources())
    if (directory/'settings.json').exists():
        if json.loads((directory/'settings.json').read_text())!=settings:raise ValueError('Episode sources or settings changed')
    else:dump(directory/'settings.json',settings)
    groups,validation,test=groups_for(partition)
    learning_rate=config.get('learning_rate',.5*64/config['hidden'])
    model=make_model(seed,config['hidden'],learning_rate)
    if checkpoint:
        payload=(directory/'model.bin').read_bytes()
        if sha256(payload).hexdigest()!=checkpoint['model_sha256']:raise ValueError('Model checkpoint differs')
        load_model(model,payload)
    _verify_bls.cache_clear();chain=OcpChain.local(4,2,genesis_timestamp=GENESIS)
    recover_model_chain(chain,rows,seed)
    dimension=model.nparam;budget=int(config['byte_budget']);horizon=config['horizon']
    profiles=config.get('profiles',PROFILES)
    kit_method=config.get('method')
    if kit_method:
        from .experiment_kit.methods import ACTIONS,make_method
        engine=make_method(kit_method,4,2,ACTIONS,horizon,budget,rng_seed=seed,
            rho=config.get('rho',.7),byte_unit=dimension*8*2,
            contexts=config.get('contexts',2),**config.get('controller_parameters',{}))
    else:
        engine=BiasAwarePDLinUCB(4,2,tuple(PROFILES),horizon,budget,policy=policy,
            rho=config.get('rho',.7),V=config.get('V',4.),alpha=config.get('alpha',.25),
            eta=config.get('eta',.15),byte_unit=dimension*8*2,contexts=2,
            time_budget=config.get('time_budget'))
    engine.warm(prior)
    for row in rows:
        token,action=engine.choose(row['selected'],row['decision']['remaining_bytes'],context=row['decision']['context'],
            elapsed=row['elapsed_before'],forced_action=forced)
        if action!=row['action']:raise ValueError('Controller replay differs')
        if kit_method and engine.last_decision!=row['decision']:
            raise ValueError('Controller decision telemetry differs during replay')
        engine.feedback(token,row['accepted'],row['app_bytes'],row['full_wall_s'],censored=row['budget_censored'])
        if kit_method and engine.state()!=row['controller']:
            raise ValueError('Controller state differs during replay')
    ledger=Ledger(directory/'budget.sqlite',budget)
    state=ledger.apply('coordinator','state',{})
    if state['reserved'] or state['spent']!=sum(r['app_bytes'] for r in rows):
        ledger.close();raise ValueError('Unsettled or unjournaled bytes: refuse automatic recovery')
    names=['coordinator']+[f'w{i}' for i in range(4)]+[f'e{i}' for i in range(4)]
    keys={n:secrets.token_bytes(32) for n in names}
    distributed=placement is not None
    place=load_placement(placement['placement'] if distributed else 'local',4)
    control=config.get('control',{})
    coordinator=control.get('coordinator','127.0.0.1')
    default_tls=ROOT/'work/finite_service_private_tls' if kit_method else directory.parent/'private_tls'
    tls_dir=Path(control.get('tls_dir',default_tls)).resolve()
    tls_material(tls_dir,coordinator)
    service=ControlServer(('0.0.0.0' if distributed else '127.0.0.1',9443 if distributed else 0),
        ledger,keys,lambda _: {},str(tls_dir/'tls.crt'),str(tls_dir/'tls.key'),
        max_workers=32).start()
    url=f'https://{coordinator}:{service.http.server_port}'
    ca=str(tls_dir/'tls.crt')
    remote_ca=control.get('remote_ca',ca)
    options=dict(placement.get('ssh',{})) if distributed else {}
    spec=dict(url=url,ca=remote_ca,keys={n:k.hex() for n,k in keys.items()},source_hashes=sources())
    cluster=transport.BACluster(groups,hidden=config['hidden'],rpc_timeout=3.,selection_authority=chain,
        placement=place,physical_faults=False,ba_control=spec,startup_timeout=120,**options)
    client=ControlClient(url=url,owner='coordinator',key=keys['coordinator'].hex(),ca=ca,timeout=3.,pool_size=4,attempts=2)
    shaper=transport.FrameShaper(RemoteBudget(client));segment=max([r['chain_segment'] for r in rows],default=-1)+1
    interrupted=[False];old_handlers={}
    def on_stop(*_):interrupted[0]=True
    for sig in (signal.SIGTERM,signal.SIGINT):old_handlers[sig]=signal.signal(sig,on_stop)
    elapsed=sum(r['full_wall_s'] for r in rows)
    initial_model_sha256=rows[0]['before_sha256'] if rows else sha256(flatten_model(model)).hexdigest()
    try:
        with cluster:
            cluster.round_id=len(rows);transport.configure(cluster.session,'zlib1');cluster.shaper=shaper
            with (directory/'rounds.jsonl').open('a') as stream:
                resumed_at=len(rows)
                for t in range(len(rows)+1,horizon+1):
                    if interrupted[0] or (stop_file and Path(stop_file).exists()):break
                    if round_limit is not None and t>resumed_at+round_limit:break
                    # Evaluator-only reference on the local host. No controller receives it.
                    expected={s:expected_update(model,groups,s) for s in engine.cohorts} if not distributed else {}
                    before=flatten_model(model);cpu_before=cluster.process_cpu();https_before=control_totals(cluster.counter_sample)
                    started=time.perf_counter();ticket=ceremony(chain,seed,t)
                    selection=ticket['selected'];world=trace(seed,t,mode);context=mode
                    if kit_method:
                        from .experiment_kit.environment import round_environment,apply_environment
                        context,world=round_environment(config['network'],seed,t)
                    physical=ledger.apply('coordinator','state',{})
                    remaining=budget-physical['spent']-physical['reserved']
                    # Conservative full broadcast threshold, known from current bytes before choice.
                    minimum=2*(len(zlib.compress(before,1))+2048)
                    available=remaining if remaining>=minimum else 0
                    token,action=engine.choose(selection,int(available),context=context,elapsed=elapsed,forced_action=forced)
                    decision=dict(engine.last_decision)
                    # Align exogenous outages to delivery, not policy computation time.
                    if kit_method:apply_environment(cluster,shaper,world)
                    else:setup_shapes(cluster,shaper,world)
                    service_start=time.perf_counter()
                    if action is None:
                        cluster.round_id=t;result=RoundResult();result.metrics['accepted']=0
                    else:
                        cluster.profile=profiles[action]
                        if config.get('family','P')=='B' and action!='reserve':
                            result=transport.direct_exact(cluster,model,ticket,profiles[action]['deadline'])
                        else:
                            family=config.get('family','P')
                            name=('R+' if action=='reserve' else 'F+')+family
                            result=cluster.run_round(model,name,selection=ticket,deadline_s=profiles[action]['deadline'])
                    service_wall=time.perf_counter()-service_start
                    cluster.gates({r:'up' for r in cluster.peers} if kit_method else {'w0':'up','e0':'up'})
                    drain=time.perf_counter()
                    state=ledger.apply('coordinator','state',{})
                    while state['reserved'] and time.perf_counter()-drain<10:
                        time.sleep(.01);state=ledger.apply('coordinator','state',{})
                    if state['reserved']:raise ValueError('Unknown in-flight reservation: stop and preserve ledger')
                    metrics=cluster.collect_metrics(t)
                    loss,accuracy=model.score(*validation)
                    model_hash=chain.record_model(t,flatten_model(model))
                    cpu_after=cluster.process_cpu();https_after=control_totals(cluster.counter_sample)
                    full=time.perf_counter()-started
                    app=state['spent']-physical['spent']
                    if app!=metrics['app_tx_bytes']:raise ValueError('Round byte ledger differs from sender meters')
                    censored=state['denied_frames']>physical['denied_frames']
                    if expected and result.accepted:
                        np.testing.assert_array_equal(result.vector,expected[tuple(sorted(selection))])
                        check=make_model(seed,config['hidden'],learning_rate);load_model(check,before);check.update(result.vector)
                        if flatten_model(check)!=flatten_model(model):raise ValueError('Applied model differs')
                    if not result.accepted and flatten_model(model)!=before:raise ValueError('Rejected round changed model')
                    engine.feedback(token,int(result.accepted),app,full,censored=censored)
                    test_loss,test_accuracy=model.score(*test)
                    row=dict(round=t,policy=policy,seed=seed,partition=partition,mode=mode,family=config.get('family','P'),
                        selected=selection,certificate=ticket,chain_segment=segment,action=action,
                        accepted=int(result.accepted),app_bytes=app,ledger=state,budget_censored=censored,
                        decision=decision,controller=engine.state(),elapsed_before=elapsed,
                        full_wall_s=full,service_wall_s=service_wall,
                        cpu_s=sum(max(0,cpu_after[n]-cpu_before[n]) for n in cpu_before),
                        https_bytes=sum(https_after[k]-https_before[k] for k in ('tx_bytes','rx_bytes')),
                        https_uncertain_sends=https_after['uncertain_partial_sends']-https_before['uncertain_partial_sends'],
                        validation_loss=loss,validation_accuracy=accuracy,test_loss=test_loss,test_accuracy=test_accuracy,
                        before_sha256=sha256(before).hexdigest(),after_sha256=sha256(flatten_model(model)).hexdigest(),
                        model_hash=model_hash,reference_verified=bool(expected),hidden_world=world,
                        errors=result.errors,metrics=metrics,
                        repair_calls=[r for r in cluster.repair_calls if r['round']==t])
                    if kit_method:
                        row.update(schema='ocp-fl-physical-round/1',method=kit_method,
                            context=context,remaining_bytes=budget-state['spent'],
                            initial_model_sha256=initial_model_sha256,
                            certificate_verified=list(chain.authorize(ticket,t,4))==list(selection),
                            verifier=dict(family='P',lossless_codec='zlib1',
                                exact_all_selected=True,accepted=int(result.accepted)),
                            coordinator_memory=process_load(),
                            child_peak_rss_sum_bytes=metrics.get('child_peak_rss_sum_bytes'),
                            profile=profiles[action] if action else None,
                            invitation_counted=True,actual_fl_bytes=app)
                    stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())
                    rows.append(row);elapsed+=full
                    temp=directory/'model.bin.tmp';temp.write_bytes(flatten_model(model));temp.replace(directory/'model.bin')
                    dump(checkpoint_path,dict(round=t,model_sha256=sha256(flatten_model(model)).hexdigest(),
                        spent=state['spent'],rows_sha256=sha256((directory/'rounds.jsonl').read_bytes()).hexdigest()))
            # Export once at a graceful boundary, not O(T^2) canonical scans.
            dump(directory/f'chain_segment_{segment:03}.json',chain.export())
            dump(directory/'ledger_audit.json',ledger.audit())
    finally:
        for sig,handler in old_handlers.items():signal.signal(sig,handler)
        client.close();service.close();ledger.close()
    if len(rows)<horizon:
        dump(directory/'interrupted.json',dict(completed_rounds=len(rows),horizon=horizon,safe_round_boundary=True))
        return dict(interrupted=True,rounds=len(rows))
    if kit_method:
        summary=dict(schema='ocp-fl-physical-episode/1',method=kit_method,seed=seed,
            partition=partition,rounds=len(rows),byte_budget=budget,
            app_bytes=sum(r['app_bytes'] for r in rows),
            invited=engine.N.tolist(),served=engine.served.tolist(),
            final_virtual_deficit=engine.Z.tolist(),
            model_sha256=sha256(flatten_model(model)).hexdigest(),
            initial_model_sha256=initial_model_sha256,segments=segment+1,
            source_sha256=settings['source_sha256'],
            scope='Raw single-episode accounting only; no comparison or ranking')
        dump(directory/'summary.json',summary)
        return summary
    invited=np.zeros(4,dtype=int);served=invited.copy()
    for r in rows:invited[r['selected']]+=1;served[r['selected']]+=r['accepted']
    q=np.divide(served,invited,out=np.full(4,np.nan),where=invited>0)
    certified=np.zeros(6);admitted=np.zeros(6)
    for r in rows:
        index=engine.cohorts.index(tuple(sorted(r['selected'])));certified[index]+=1;admitted[index]+=r['accepted']
    count=sum(r['accepted'] for r in rows)
    tv=float(np.abs(certified/horizon-admitted/count).sum()/2) if count else None
    final_test_loss,final_test_accuracy=model.score(*test)
    summary=dict(policy=policy,seed=seed,partition=partition,mode=mode,family=config.get('family','P'),
        rounds=horizon,accepted=count,acceptance=count/horizon,app_bytes=sum(r['app_bytes'] for r in rows),byte_budget=budget,
        bytes_per_accepted=sum(r['app_bytes'] for r in rows)/count if count else None,
        full_wall_s=sum(r['full_wall_s'] for r in rows),cpu_s=sum(r['cpu_s'] for r in rows),
        https_bytes=sum(r['https_bytes'] for r in rows),invited=invited.tolist(),served=served.tolist(),
        conditional_success=[float(x) if np.isfinite(x) else None for x in q],
        q_min=float(np.min(q)) if np.all(invited>0) else None,
        q_range=float(np.max(q)-np.min(q)) if np.all(invited>0) else None,
        service_deficit=float(np.maximum(0,engine.rho*invited-served).sum()/invited.sum()),
        final_virtual_deficit=engine.Z.tolist(),cohort_tv=tv,certified_uniform_tv=float(np.abs(certified/horizon-1/6).sum()/2),
        test_accuracy=final_test_accuracy,test_loss=final_test_loss,model_sha256=sha256(flatten_model(model)).hexdigest(),
        budget_censored_rounds=sum(r['budget_censored'] for r in rows),
        episode_wall_this_session_s=time.perf_counter()-starting,segments=segment+1,
        peak_children_rss_bytes=max((r['metrics'].get('child_peak_rss_sum_bytes',0) for r in rows),default=0))
    dump(directory/'summary.json',summary)
    return summary
