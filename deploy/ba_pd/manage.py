"""Команды координатора BA: подготовка, пилот, продолжение, аудит и экспорт.

Этот файл выполняет SSH только по явной команде оператора. Покупки серверов,
изменения баланса и самостоятельного запуска облака при импорте нет.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import shlex
import statistics as st
import subprocess
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from adaptive_planning.ba_experiment import dump,tls_material  # noqa: E402
from adaptive_planning.ba_study import comparison_plan,save_plan,base_config,run  # noqa: E402
from deploy.ba_pd.audit import audit  # noqa: E402

COORDINATOR='77.233.212.217'
WORKERS=('194.87.130.82','5.129.237.53')
STATE=ROOT/'deploy/ba_pd/state'
TAG='v0.9.0-rc.1'


def execute(command,**kwargs):return subprocess.run(list(map(str,command)),check=True,**kwargs)


def ssh_options():
    options=['-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=10']
    key=ROOT/'deploy/timeweb/state/coordinator_key'
    if key.exists():options[:0]=['-i',str(key)]
    return options


def ssh(host,command,**kwargs):
    if host not in WORKERS:raise ValueError('Неизвестный worker')
    return execute(['ssh',*ssh_options(),f'root@{host}',command],**kwargs)


def prepare():
    STATE.mkdir(parents=True,exist_ok=True);STATE.chmod(0o700)
    tls_material(STATE,COORDINATOR)
    for host in WORKERS:
        command=(f'cd {shlex.quote(str(ROOT))} && git diff --quiet && git diff --cached --quiet && '
                 f'git fetch origin tag {TAG} && git switch --detach {TAG}')
        ssh(host,command)
        ssh(host,f'mkdir -p {shlex.quote(str(STATE))} && chmod 700 {shlex.quote(str(STATE))}')
        execute(['scp',*ssh_options(),STATE/'tls.crt',f'root@{host}:{STATE}/tls.crt'])
    placement=dict(placement={'roles':dict(w0=WORKERS[0],w1=WORKERS[0],w2=WORKERS[1],w3=WORKERS[1],
        e0='local',e1=WORKERS[0],e2='local',e3=WORKERS[1])},
        ssh=dict(ssh_user='root',ssh_options=ssh_options(),remote_dir=str(ROOT),remote_python='.venv/bin/python'),
        control=dict(coordinator=COORDINATOR,tls_dir=str(STATE),remote_ca=str(STATE/'tls.crt')))
    dump(STATE/'placement.json',placement)
    print('Подготовлены два worker и четыре логические edge-роли на трёх существующих серверах.')


def check():
    code=("import json,os,platform,subprocess;from adaptive_planning import __version__;"
          "from adaptive_planning.ba_experiment import sources;from hashlib import sha256;from shutil import disk_usage;"
          "print(json.dumps(dict(version=__version__,python=platform.python_version(),"
          "cpus=os.cpu_count(),source_sha256=sha256(json.dumps(sources(),sort_keys=True).encode()).hexdigest(),"
          "disk_free_GiB=disk_usage('.').free/1024**3,"
          "clock=subprocess.check_output(['chronyc','tracking'],text=True))))")
    command=f'cd {shlex.quote(str(ROOT))} && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -c {shlex.quote(code)}'
    reports={}
    for host in WORKERS:
        reports[host]=json.loads(ssh(host,command,capture_output=True,text=True).stdout)
    reports[COORDINATOR]=json.loads(subprocess.check_output([sys.executable,'-c',code],cwd=ROOT,text=True))
    for host,r in reports.items():
        if r['version']!='0.9.0rc1':raise ValueError(f'Не та версия на {host}')
        if r['disk_free_GiB']<.5:raise ValueError(f'Для сохранения данных нужно освободить место на {host}')
        offset=re.search(r'System time\s*:\s*([0-9.]+)',r['clock'])
        if not offset or float(offset.group(1))>.005 or not re.search(r'Leap status\s*:\s*Normal',r['clock']):
            raise ValueError(f'Часы {host} не синхронизированы в пределах 5 мс')
    if len({r['source_sha256'] for r in reports.values()})!=1:raise ValueError('Исходники координатора и workers различаются')
    dump(STATE/'health.json',reports);print(json.dumps(reports,ensure_ascii=False,indent=2))


def cloud_smoke(out):
    placement=json.loads((STATE/'placement.json').read_text())
    config=base_config(512,2,20_000_000);config['control']=placement['control']
    save_plan(out,dict(kind='smoke',jobs=[dict(name='P_repair',policy='reactive',seed=933001,
        partition='non_iid',mode=1,forced='repair',config=config)],placement=placement))
    print(run(out))


def pilot_plan(out,calibration,smoke=None,control='reactive'):
    plan=comparison_plan(out,calibration,cloud=True,placement=STATE/'placement.json',cloud_control=control)
    duration=None
    if smoke:
        rows=[]
        for f in (Path(smoke)/'runs').glob('*/rounds.jsonl'):rows.extend(json.loads(x) for x in f.read_text().splitlines())
        if rows:
            mean=st.mean(r['full_wall_s'] for r in rows)
            duration=dict(rounds=480,episodes=8,estimated_minutes=(mean*480+8*30)/60,
                conservative_minutes=(mean*480*1.5+8*45)/60,
                basis='Облачный smoke; два раунда не дают точного прогноза хвостов')
    dump(Path(out)/'resource_estimate.json',duration or dict(rounds=480,episodes=8,
        basis='Нужен измеренный облачный smoke для оценки времени этого оборудования'))
    print(json.dumps(dict(plan_sha256=plan['plan_sha256'],episodes=8,rounds=480,duration=duration),ensure_ascii=False))


def confirmation_plan(pilot,out):
    pilot=Path(pilot);decision=json.loads((pilot/'decision.json').read_text())
    if decision['cloud_pilot']!='GO':raise ValueError('Пилот не прошёл критерий; подтверждающая серия не обоснована')
    analysis=json.loads((pilot/'analysis.json').read_text())
    pairs=[r for r in analysis['paired'] if r['partition']=='non_iid']
    if not pairs:raise ValueError('Нет парных независимых блоков')
    # Strongest observed control, selected on pilot only; confirmation uses fresh blocks.
    control=min(pairs,key=lambda r:r['q_min_difference'])
    differences=[r['q_min'] for r in control['raw_block_differences']]
    if len(differences)<2:raise ValueError('Нужно не менее двух пилотных блоков')
    sd=st.stdev(differences);n=max(4,math.ceil(((1.96+.84)*sd/.05)**2))
    if n>24:raise ValueError(f'Оценка требует {n} блоков; сначала проверить доступный ресурс, план автоматически не сокращён')
    old=json.loads((pilot/'plan.json').read_text());policies=list(dict.fromkeys(['BA_PD',control['baseline'],'reactive']))
    config=dict(old['jobs'][0]['config'],horizon=80)
    config['byte_budget']=math.floor(old['jobs'][0]['config']['byte_budget']*80/60)
    jobs=[]
    for seed in range(934101,934101+n):
        for policy in policies:jobs.append(dict(name=f'{seed}_non_iid_{policy}',policy=policy,seed=seed,partition='non_iid',mode=1,config=config))
    plan=save_plan(out,dict(kind='confirmation',jobs=jobs,mode=1,seeds=list(range(934101,934101+n)),
        prior=old['prior'],placement=old['placement'],policies=policies,cloud=True,
        pilot_plan_sha256=old['plan_sha256'],sizing=dict(delta=.05,pilot_sd=sd,blocks=n,
            approximate_power=.8,normal_approximation=True,warning='Два пилотных блока дают нестабильную оценку мощности')))
    print(json.dumps(dict(blocks=n,policies=policies,rounds=len(jobs)*80,plan_sha256=plan['plan_sha256']),ensure_ascii=False))


def export(out,destination,draft_tag=None):
    out=Path(out);destination=Path(destination)
    if not (out/'analysis.json').exists():raise ValueError('Сначала выполнить summarize/audit')
    if not json.loads((out/'analysis.json').read_text()).get('complete'):
        raise ValueError('Неполную серию следует сохранить как диагностику; финальный экспорт требует всех эпизодов')
    audit(out)
    with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED) as archive:
        for f in sorted(out.rglob('*')):
            if not f.is_file() or any('private' in p for p in f.relative_to(out).parts) or f.suffix in ('.key','.crt','.cnf') or f.name.startswith('tls.'):continue
            if f.name.endswith(('-wal','-shm')):continue
            archive.write(f,Path(out.name)/f.relative_to(out))
    destination.with_suffix(destination.suffix+'.sha256').write_text(sha256(destination.read_bytes()).hexdigest()+'  '+destination.name+'\n')
    if draft_tag:
        note=destination.with_suffix('.notes.md')
        note.write_text(f'Исследовательские данные BA-PD-LinUCB. Замороженный план: {json.loads((out/"plan.json").read_text())["plan_sha256"]}.\n'
                        'Облачные результаты требуют анализа парных блоков; превосходство автоматически не заявляется.\n')
        execute(['gh','release','create',draft_tag,destination,destination.with_suffix(destination.suffix+'.sha256'),
            '--repo','Marypvlva/ocp-fl-pd-linucb','--draft','--prerelease','--target','research/ba-pd-linucb',
            '--title',draft_tag,'--notes-file',note])
    print(destination)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    sub.add_parser('prepare');sub.add_parser('check')
    q=sub.add_parser('smoke');q.add_argument('--out',type=Path,required=True)
    q=sub.add_parser('pilot-plan');q.add_argument('--out',type=Path,required=True)
    q.add_argument('--calibration',type=Path,required=True);q.add_argument('--smoke',type=Path)
    q.add_argument('--control',choices=['reactive','LP'],default='reactive')
    q=sub.add_parser('confirmation-plan');q.add_argument('--pilot',type=Path,required=True);q.add_argument('--out',type=Path,required=True)
    q=sub.add_parser('export');q.add_argument('--out',type=Path,required=True);q.add_argument('--zip',type=Path,required=True);q.add_argument('--draft-tag')
    args=p.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='check':check()
    elif args.action=='smoke':cloud_smoke(args.out)
    elif args.action=='pilot-plan':pilot_plan(args.out,args.calibration,args.smoke,args.control)
    elif args.action=='confirmation-plan':confirmation_plan(args.pilot,args.out)
    else:export(args.out,args.zip,args.draft_tag)


if __name__=='__main__':main()
