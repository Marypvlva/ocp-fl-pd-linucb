"""Serial physical execution, graceful round-boundary stop, explicit resume."""
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import time

from .plans import verify, save
from ..paths import ROOT


@contextmanager
def exclusive(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('Another runner or stopped-data operation holds '+str(path)) from exc
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def episode_config(plan, job):
    params = dict(plan['controller_params'].get('common', {}))
    params.update(plan['controller_params'].get(job['method'], {}))
    return dict(horizon=plan['horizon'], byte_budget=plan['byte_budget'], hidden=plan['hidden'],
                rho=plan['rho'], learning_rate=plan['learning_rate'], method=job['method'],
                contexts=plan['contexts'], profiles=plan['profiles'], network=plan['network'],
                controller_parameters=params, control=plan['control'], family='P')


def run(directory, *, resume=False, round_limit=None):
    directory = Path(directory).resolve()
    plan = verify(directory)
    tls_dir=plan['control'].get('tls_dir')
    if tls_dir and Path(tls_dir).resolve().is_relative_to(directory):
        raise ValueError('TLS private material must be outside the exported experiment tree')
    from ..clock import MODE
    if MODE != 'wall':
        raise ValueError('Physical runs require ADAPTIVE_CLOCK=wall before Python starts')
    if round_limit is not None and round_limit < 1:
        raise ValueError('Positive round limit required')
    from ..ba_experiment import run_episode
    with exclusive(ROOT/'results/.physical-kit.lock'), exclusive(directory/'.run.lock'):
        if (directory/'runs').exists() and any((directory/'runs').iterdir()) and not resume:
            raise ValueError('Results already exist; audit and use run --resume')
        stop = directory/'STOP'
        if resume:
            stop.unlink(missing_ok=True)
        elif stop.exists():
            raise ValueError('Stop marker exists; use --resume to clear it explicitly')
        save(directory/'execution.json', dict(state='running', started_unix=time.time()))
        try:
            for job in plan['jobs']:
                if stop.exists():
                    break
                target = directory/'runs'/job['id']
                if (target/'summary.json').exists():
                    continue
                save(directory/'execution.json', dict(state='running', current_job=job['id'], updated_unix=time.time()))
                outcome = run_episode(episode_config(plan, job), target, policy=job['method'],
                    seed=job['paired_seed'], partition=plan['partition'], mode=0,
                    placement=plan['placement'], stop_file=stop, round_limit=round_limit)
                print(json.dumps(dict(job=job['id'], rounds=outcome['rounds'],
                                     interrupted=outcome.get('interrupted', False))), flush=True)
                if outcome.get('interrupted'):
                    break
        finally:
            state = progress(directory)
            save(directory/'execution.json', dict(state='complete' if state['complete'] else 'stopped',
                                                  updated_unix=time.time(), progress=state))
        return progress(directory)


def progress(directory):
    directory = Path(directory)
    # No source check or full growing JSONL parse is necessary to view progress.
    plan = verify(directory, check_sources=False)
    jobs = []
    for job in plan['jobs']:
        target = directory/'runs'/job['id']
        checkpoint = target/'checkpoint.json'
        data = json.loads(checkpoint.read_text()) if checkpoint.exists() else {}
        jobs.append(dict(job=job['id'], rounds=data.get('round', 0),
                         bytes_spent=data.get('spent', 0), complete=(target/'summary.json').exists()))
    return dict(jobs=jobs, planned_jobs=len(jobs), planned_rounds=len(jobs)*plan['horizon'],
                committed_rounds=sum(j['rounds'] for j in jobs),
                complete=all(j['complete'] and j['rounds'] == plan['horizon'] for j in jobs),
                stop_requested=(directory/'STOP').exists())


def stop(directory):
    directory = Path(directory)
    verify(directory, check_sources=False)
    (directory/'STOP').touch()
    return dict(stop_requested=True, boundary='after current fully settled physical round')
