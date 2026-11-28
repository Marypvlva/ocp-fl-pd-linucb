"""Повторная проверка BA: OCP-сертификаты, реальные байты и причинные решения."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from adaptive_planning.ba_pd_linucb import BiasAwarePDLinUCB  # noqa: E402
from adaptive_planning.ba_experiment import dump  # noqa: E402
from adaptive_planning.ba_study import fingerprint  # noqa: E402
from adaptive_planning.ocp_chain import verify_certificate  # noqa: E402
from adaptive_planning.ocp_randomness import BeaconSpec,LocalTestBeacon  # noqa: E402


def audit(out):
    out=Path(out);plan=json.loads((out/'plan.json').read_text())
    if fingerprint(plan)!=plan['plan_sha256']:raise ValueError('Изменён план')
    checked=[];total=0;recovered=0;budget_stops=0;attempts=0
    for job in plan['jobs']:
        directory=out/'runs'/job['name']
        if not (directory/'summary.json').exists():raise ValueError(f'Неполный эпизод {job["name"]}')
        summary=json.loads((directory/'summary.json').read_text())
        rows=[json.loads(x) for x in (directory/'rounds.jsonl').read_text().splitlines()]
        config=job['config'];d=75*config['hidden']+10
        engine=BiasAwarePDLinUCB(4,2,tuple(plan.get('profiles',{'economy':{},'repair':{},'reserve':{}})),
            config['horizon'],config['byte_budget'],policy=job['policy'],rho=config.get('rho',.7),
            V=config.get('V',4.),alpha=config.get('alpha',.25),eta=config.get('eta',.15),byte_unit=d*8*2,
            contexts=2,time_budget=config.get('time_budget'))
        engine.warm(plan.get('prior',()))
        segments={}
        for f in directory.glob('chain_segment_*.json'):
            segments[int(f.stem.rsplit('_',1)[1])]=json.loads(f.read_text())
        invited=np.zeros(4,dtype=int);served=invited.copy();z=np.zeros(4);spent=0
        for t,row in enumerate(rows,1):
            assert row['round']==t and len(set(row['selected']))==2
            chain=segments[row['chain_segment']];spec=BeaconSpec(**chain['beacon_spec'])
            assert spec==LocalTestBeacon().spec
            ticket=row['certificate'];assert ticket['chain_id']==chain['chain_id'] and ticket['contract']==chain['contract']
            assert list(verify_certificate(ticket,spec))==row['selected']
            receipts={r['block_number']:r for r in chain['receipts']}
            assert receipts[ticket['block_number']]['block_hash']==ticket['block_hash']
            anchors={r['round']:r['modelHash'] for r in chain['model_events']}
            assert anchors[t]==row['model_hash']
            token,action=engine.choose(row['selected'],row['decision']['remaining_bytes'],context=row['mode'],
                elapsed=row['elapsed_before'],forced_action=job.get('forced'))
            assert action==row['action']
            for name in ('observed_mean','ucb','estimated_cost','normalized_scores','shadow_deficit'):
                np.testing.assert_allclose(engine.last_decision[name],row['decision'][name],rtol=1e-11,atol=1e-11)
            cost=row['app_bytes'];assert type(cost) is int and cost>=0
            assert cost==row['metrics']['app_tx_bytes']
            spent+=cost;assert spent==row['ledger']['spent']<=config['byte_budget'] and row['ledger']['reserved']==0
            if not row['accepted']:assert row['before_sha256']==row['after_sha256']
            engine.feedback(token,row['accepted'],cost,row['full_wall_s'],censored=row['budget_censored'])
            selected=row['selected'];invited[selected]+=1;served[selected]+=row['accepted']
            z[selected]=np.maximum(0,z[selected]+engine.rho-row['accepted'])
            np.testing.assert_allclose(engine.Z,z,atol=1e-12)
            np.testing.assert_allclose(row['controller']['deficit'],z,atol=1e-12)
            recovered+=int(row['accepted'] and bool(row['repair_calls']))
            budget_stops+=int(row['budget_censored']);attempts+=1
        assert sum(served)==2*sum(r['accepted'] for r in rows)
        np.testing.assert_array_equal(invited,summary['invited']);np.testing.assert_array_equal(served,summary['served'])
        assert spent==summary['app_bytes']
        with sqlite3.connect(f'file:{directory/"budget.sqlite"}?mode=ro',uri=True) as db:
            raw_spent,raw_reserved=db.execute('SELECT COALESCE(SUM(sent),0),COALESCE(SUM(CASE WHEN sent IS NULL THEN size ELSE 0 END),0) FROM frames').fetchone()
            assert raw_spent==spent and raw_reserved==0
            assert db.execute('SELECT limit_bytes FROM config').fetchone()[0]==config['byte_budget']
            assert db.execute('SELECT COUNT(*) FROM frames WHERE sent<0 OR sent>size').fetchone()[0]==0
        checkpoint=json.loads((directory/'checkpoint.json').read_text())
        assert checkpoint['rows_sha256']==sha256((directory/'rounds.jsonl').read_bytes()).hexdigest()
        assert checkpoint['model_sha256']==sha256((directory/'model.bin').read_bytes()).hexdigest()==summary['model_sha256']
        total+=len(rows);checked.append(dict(job=job['name'],rounds=len(rows),ledger_exact=True,
            controller_replayed=True,certificate_verified=True,chain_segments=len(segments)))
    result=dict(complete=True,episodes=len(checked),rounds=total,successful_rounds_with_recovery=recovered,
        budget_censored_attempts=budget_stops,checked=checked,
        scope='Исходный verifier и независимые SQL-суммы/очереди; не доказательство production-консенсуса или семантической честности градиента')
    dump(out/'audit.json',result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    result=audit(args.out);print(json.dumps({k:v for k,v in result.items() if k!='checked'},ensure_ascii=False))


if __name__=='__main__':main()
