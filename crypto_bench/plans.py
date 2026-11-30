"""Frozen protocol/input/source versions; serial execution and raw audit."""
from contextlib import contextmanager
import csv
import fcntl
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import subprocess
import zipfile

from .fixtures import load
from .primitives import canonical
from .runner import PROTOCOLS, SCENARIOS, run_case
from .wire import runtime_versions, source_hashes


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def network_config(value=None):
    config = dict(mode='natural', codec='zlib1', timeout_s=180., rate_MBps=[0.]*4, delay_ms=[0.]*4)
    value = value or {}
    if set(value)-set(config):
        raise ValueError('Unknown network option')
    config.update(value)
    if config['mode'] not in ('natural', 'controlled') or config['codec'] not in ('none', 'zlib1'):
        raise ValueError('Invalid network mode/codec')
    for key in ('rate_MBps', 'delay_ms'):
        vals = config[key]
        if len(vals) != 4 or any(type(v) not in (int,float) or not math.isfinite(v) or v < 0 for v in vals):
            raise ValueError('Four finite nonnegative values required for '+key)
    if max(config['delay_ms']) > 1000 or not 1 <= config['timeout_s'] <= 3600:
        raise ValueError('Invalid delay/timeout')
    if config['mode'] == 'natural' and any(config['rate_MBps']+config['delay_ms']):
        raise ValueError('Injected pacing/latency requires controlled mode')
    return config


def create(directory, fixture, *, protocols=PROTOCOLS, scenarios=('honest',), repeats=1,
           threshold=3, network=None, placement=None):
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise ValueError('Plan destination must be new/empty')
    if (not protocols or len(set(protocols)) != len(protocols) or not set(protocols) <= set(PROTOCOLS) or
            not scenarios or len(set(scenarios)) != len(scenarios) or not set(scenarios) <= set(SCENARIOS) or
            type(repeats) is not int or repeats < 1 or type(threshold) is not int or not 3 <= threshold <= 4):
        raise ValueError('Invalid plan or weakened threshold')
    _, meta = load(fixture)
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(fixture, directory/'updates.npy')
    shutil.copyfile(Path(fixture).with_suffix('.json'), directory/'updates.json')
    jobs = [dict(id=f'r{r:04d}_{scenario}_{method}', protocol=method, scenario=scenario, repeat=r)
            for r in range(repeats) for scenario in scenarios for method in protocols]
    plan = dict(schema='ocp-crypto-plan/1', protocols=list(protocols), scenarios=list(scenarios),
                repeats=repeats, threshold=threshold, network=network_config(network), placement=placement,
                fixture_sha256=meta['sha256'], dimension=meta['dimension'], clients=4, jobs=jobs,
                frozen_author_tag='v0.10.0-rc.1', source_sha256=source_hashes(),
                runtime_versions=runtime_versions(),
                commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    save(directory/'plan.json', plan)
    digest = sha256((directory/'plan.json').read_bytes()).hexdigest()
    (directory/'plan.sha256').write_text(digest+'\n')
    return plan


def verify(directory):
    directory = Path(directory)
    raw = (directory/'plan.json').read_bytes()
    if sha256(raw).hexdigest() != (directory/'plan.sha256').read_text().strip():
        raise ValueError('Frozen plan bytes changed')
    plan = json.loads(raw)
    if plan['source_sha256'] != source_hashes() or plan['runtime_versions'] != runtime_versions():
        raise ValueError('Frozen code or dependency versions changed')
    _, fixture = load(directory/'updates.npy')
    if fixture['sha256'] != plan['fixture_sha256']:
        raise ValueError('Input fixture changed')
    return plan


@contextmanager
def lock(directory):
    with (Path(directory)/'.run.lock').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('Series still running; stop at a case boundary') from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def run(directory, *, resume=False, queue_drained=False):
    directory = Path(directory); plan = verify(directory)
    if plan['placement'] and not queue_drained:
        raise ValueError('Remote launch blocked: current cloud queue must finish first; then supply --queue-drained')
    with lock(directory):
        if (directory/'runs').exists() and not resume:
            raise ValueError('Existing series; use --resume for untouched completed cases only')
        if resume:
            (directory/'STOP').unlink(missing_ok=True)
        for job in plan['jobs']:
            if (directory/'STOP').exists():
                break
            target = directory/'runs'/job['id']
            if target.exists():
                if (target/'result.json').exists():
                    continue
                raise ValueError('Hard-killed case is preserved; use a new plan, never silently rerun/overwrite it')
            result = run_case(directory/'updates.npy', target, protocol=job['protocol'], scenario=job['scenario'],
                              threshold=plan['threshold'], network=plan['network'], placement=plan['placement'],
                              queue_drained=queue_drained)
            print(json.dumps(dict(job=job['id'],outcome=result['outcome'])),flush=True)
            if result['outcome']=='interrupted':break
        return progress(directory)


def progress(directory):
    directory=Path(directory);plan=json.loads((directory/'plan.json').read_text())
    completed=[j['id'] for j in plan['jobs'] if (directory/'runs'/j['id']/'result.json').exists()]
    return dict(planned_cases=len(plan['jobs']), completed_cases=len(completed), complete=len(completed)==len(plan['jobs']))


def audit(directory):
    directory=Path(directory);plan=verify(directory);checked=[]
    with lock(directory):
        for job in plan['jobs']:
            case=directory/'runs'/job['id']
            if not (case/'result.json').exists():
                raise ValueError('Missing case '+job['id'])
            row=json.loads((case/'result.json').read_text())
            messages=[json.loads(line) for line in (case/'messages.jsonl').read_text().splitlines()]
            protocol=[m for m in messages if m['operation'] not in ('initialize','close')]
            if row['application_bytes']!=sum(m['tx_application_bytes']+m['rx_application_bytes'] for m in protocol):
                raise ValueError('Frame accounting mismatch')
            for msg in messages:
                for kind in ('request','response'):
                    if msg[kind+'_payload_bytes']:
                        name=msg[kind+'_payload_sha256'];path=case/'payloads'/name
                        if sha256(path.read_bytes()).hexdigest()!=name:
                            raise ValueError('Raw payload blob changed')
            if row['fixture_sha256']!=plan['fixture_sha256'] or row['dimension']!=plan['dimension']:
                raise ValueError('Protocol inputs are not paired')
            if row['protocol_accepted'] and not row['evaluator_truth_match']:
                raise ValueError('CRYPTOGRAPHIC FAILURE: an incorrect aggregate was accepted')
            if row['ocp_full_roster_accepted'] and (not row['protocol_accepted'] or row['included_clients']!=[0,1,2,3]):
                raise ValueError('Survivor-only aggregation relabelled as full-roster success')
            expected_accept=job['scenario'] in ('honest','drop_before_upload','drop_after_upload')
            if plan['threshold']==4 and job['scenario'] in ('drop_before_upload','drop_after_upload'):expected_accept=False
            if row['protocol_accepted']!=expected_accept:
                raise ValueError('Unexpected technical outcome; preserve negative records: '+job['id'])
            if job['scenario']=='tamper_aggregate' and row['outcome']!='rejected_tampering':
                raise ValueError('Tampering fixture aborted before the intended cryptographic check')
            checked.append(dict(job=job['id'],outcome=row['outcome'],actual_application_frames_checked=True))
    result=dict(complete=True,checked=checked,scope='Technical/raw-payload audit; not a proof of protocol security')
    save(directory/'audit.json',result)
    return result


def export(directory, destination):
    directory=Path(directory);destination=Path(destination)
    if destination.exists() or destination.resolve().is_relative_to(directory.resolve()):
        raise ValueError('Use a new export destination outside the series')
    verify(directory)
    with lock(directory):
        rows=[dict(job=p.parent.name,**json.loads(p.read_text())) for p in sorted((directory/'runs').glob('*/result.json'))]
        destination.mkdir(parents=True)
        save(destination/'results.json',rows)
        (destination/'results.jsonl').write_text(''.join(json.dumps(row,allow_nan=False)+'\n' for row in rows))
        fields=sorted(set().union(*(set(r) for r in rows))) if rows else ['job']
        with (destination/'results.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
            for row in rows:
                writer.writerow({k:json.dumps(v,allow_nan=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})
        manifest={}
        with zipfile.ZipFile(destination/'raw.zip','x',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(directory.rglob('*')):
                if p.is_symlink():raise ValueError('Symlink in experiment tree')
                if p.is_file() and p.name!='.run.lock':
                    if p.suffix in ('.key','.pem'):raise ValueError('Private keys must remain outside exports')
                    rel=p.relative_to(directory).as_posix();manifest[rel]=sha256(p.read_bytes()).hexdigest();z.write(p,rel)
            z.writestr('SHA256.json',canonical(manifest))
        save(destination/'export.json',dict(rows=len(rows),raw_files=manifest,
             negative_results_filtered=False,sha256=sha256((destination/'raw.zip').read_bytes()).hexdigest()))
        return dict(rows=len(rows),archive=str(destination/'raw.zip'))
