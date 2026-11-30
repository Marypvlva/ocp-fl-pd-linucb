"""Immutable, operator-selected plans. Creation never starts an experiment."""
from hashlib import sha256
import copy
import itertools
import json
from pathlib import Path
import subprocess
import importlib.metadata
import platform

import numpy as np

from .environment import validate_network
from .methods import ACTIONS, ABLATIONS, REGISTRY, make_method
from ..paths import ROOT


HORIZONS = (60, 96, 120, 288, 480, 1200)
SCHEMA = 'ocp-fl-physical-kit/1'


def runtime_versions():
    names=('numpy','scipy','scikit-learn','cryptography','web3','eth-tester','py-ecc','py-evm')
    return dict(python=platform.python_version(),
                packages={name:importlib.metadata.version(name) for name in names})


def canonical(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp')
    with temp.open('wb') as stream:
        import os
        stream.write(canonical(value)); stream.flush(); os.fsync(stream.fileno())
    temp.replace(path)


def source_hashes():
    paths = list((ROOT/'adaptive_planning').rglob('*.py'))
    paths += [ROOT/'contracts/OcpfScheduler.sol', ROOT/'contracts/artifacts/OcpfScheduler.json', ROOT/'pyproject.toml']
    return {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def validate_profiles(profiles):
    from ..ba_experiment import PROFILES
    if set(profiles) != set(PROFILES):
        raise ValueError('Exactly three shared physical profiles required')
    import math
    for name, values in profiles.items():
        if set(values)-{'deadline', 'compute_window', 'aggregate_window', 'resume_window', 'retry_compute', 'retry_edge'}:
            raise ValueError('Unknown profile field: '+name)
        if not {'deadline', 'compute_window', 'aggregate_window', 'retry_compute', 'retry_edge'} <= set(values):
            raise ValueError('Incomplete profile: '+name)
        for key, value in values.items():
            if key.startswith('retry_'):
                if type(value) is not bool:
                    raise ValueError('Boolean retry flags required')
            elif type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError('Positive finite physical windows required')
        if any(values[k] > values['deadline'] for k in values if k.endswith('_window')):
            raise ValueError('Stage window exceeds round deadline')
        if values['deadline']>60:
            raise ValueError('Physical protocol deadline cannot exceed 60 seconds')
    return profiles


def validate(plan, *, technical=False):
    if plan.get('schema') != SCHEMA:
        raise ValueError('Unknown plan schema')
    if plan['suite'] not in ('core', 'ablations', 'calibration', 'smoke'):
        raise ValueError('Unknown suite')
    allowed = set(REGISTRY) if plan['suite'] == 'core' else set(ABLATIONS)|{'finite_service'}
    if plan['suite'] == 'calibration':
        allowed = {'fixed_economy', 'fixed_repair', 'fixed_reserve'}
    if plan['suite'] == 'smoke':
        allowed = set(REGISTRY)|set(ABLATIONS)
    if not plan['methods'] or len(set(plan['methods'])) != len(plan['methods']) or not set(plan['methods']) <= allowed:
        raise ValueError('Invalid or duplicate methods for selected suite')
    for field in ('seeds',):
        if (not plan[field] or len(set(plan[field])) != len(plan[field]) or
                any(type(s) is not int or s < 0 for s in plan[field])):
            raise ValueError('Distinct nonnegative integer seeds required')
    if type(plan['blocks']) is not int or plan['blocks'] < 1:
        raise ValueError('Positive independent block count required')
    if not technical and plan['horizon'] not in HORIZONS:
        raise ValueError('Supported experiment horizons: '+str(HORIZONS))
    if type(plan['horizon']) is not int or plan['horizon'] < 1:
        raise ValueError('Invalid horizon')
    if type(plan['byte_budget']) is not int or plan['byte_budget'] < 1:
        raise ValueError('Positive byte budget required')
    if type(plan['hidden']) is not int or not 1 <= plan['hidden'] <= 4096:
        raise ValueError('Model hidden width outside 1..4096')
    if plan['partition'] not in ('iid', 'non_iid'):
        raise ValueError('Invalid partition')
    if type(plan['contexts']) is not int or not 1 <= plan['contexts'] <= 42:
        raise ValueError('Invalid context count')
    if type(plan['learning_rate']) not in (int, float) or not np.isfinite(plan['learning_rate']) or plan['learning_rate'] <= 0:
        raise ValueError('Positive finite learning rate required')
    plan['network'] = validate_network(plan['network'], plan['contexts'])
    validate_profiles(plan['profiles'])
    if plan.get('family', 'P') != 'P':
        raise ValueError('The unified kit fixes the same P verifier/disclosure family for all methods')
    if set(plan['controller_params'])-set(REGISTRY)-set(ABLATIONS)-{'common'}:
        raise ValueError('Controller parameters refer to unknown method')
    for method in plan['methods']:
        params = parameters(plan, method)
        make_method(method, 4, 2, ACTIONS, plan['horizon'], plan['byte_budget'], **params)
    if plan.get('placement'):
        from ..distributed import load_placement
        roles = load_placement(plan['placement']['placement'], 4)
        if set(roles) != {f'{r}{i}' for r in ('w', 'e') for i in range(4)}:
            raise ValueError('Exactly four worker and four edge roles required')
        if not {'coordinator', 'tls_dir', 'remote_ca'} <= set(plan['control']):
            raise ValueError('Remote placement requires existing coordinator TLS configuration')
    return plan


def parameters(plan, method):
    params = dict(plan['controller_params'].get('common', {}))
    params.update(plan['controller_params'].get(method, {}))
    if set(params) & {'population', 'sample_size', 'actions', 'horizon', 'budget', 'policy', 'rng_seed', 'byte_unit', 'contexts', 'rho', 'time_budget'}:
        raise ValueError('Reserved controller parameter; use the shared plan field')
    return dict(params, rho=plan['rho'], contexts=plan['contexts'], byte_unit=(65*plan['hidden']+10*plan['hidden']+10)*16)


def jobs(plan):
    result = []
    seen = set()
    for block, seed in itertools.product(range(plan['blocks']), plan['seeds']):
        paired_seed = int.from_bytes(sha256(f'ocp-kit/v1/{seed}/{block}'.encode()).digest()[:8], 'big')
        if paired_seed in seen:
            raise ValueError('Paired-seed collision; select a different seed/block set')
        seen.add(paired_seed)
        order = list(plan['methods'])
        np.random.default_rng(np.random.SeedSequence([seed, block, 10010])).shuffle(order)
        for method in order:
            result.append(dict(id=f'b{block:04d}_s{seed}_{method}', block=block, seed=seed,
                               paired_seed=paired_seed, method=method))
    return result


def create(*, methods, seeds, blocks, horizon, byte_budget, rho, hidden, partition,
           suite='core', network=None, profiles=None, controller_params=None,
           placement=None, control=None, contexts=2, learning_rate=None):
    from ..ba_experiment import PROFILES
    plan = dict(schema=SCHEMA, suite=suite, methods=list(methods), seeds=list(seeds), blocks=blocks,
                horizon=horizon, byte_budget=byte_budget, rho=rho, hidden=hidden, partition=partition,
                contexts=contexts, family='P', network=network or {}, profiles=copy.deepcopy(profiles or PROFILES),
                controller_params=controller_params or {}, placement=placement, control=control or {},
                learning_rate=learning_rate if learning_rate is not None else .5*64/hidden,
                pairing_scope='same initial model, OCP seeds, controlled trace; natural physical timing not replayable')
    if not isinstance(plan['learning_rate'], (int, float)) or not np.isfinite(plan['learning_rate']) or plan['learning_rate'] <= 0:
        raise ValueError('Positive finite learning rate required')
    return validate(plan, technical=suite in ('smoke', 'calibration'))


def freeze(directory):
    directory = Path(directory)
    path = directory/'plan.json'
    if (directory/'plan.sha256').exists():
        raise ValueError('Plan already frozen; create a new directory to change it')
    plan = validate(json.loads(path.read_text()), technical=json.loads(path.read_text())['suite'] in ('smoke', 'calibration'))
    plan['source_sha256'] = source_hashes()
    plan['runtime_versions'] = runtime_versions()
    plan['runtime_platform'] = platform.platform()
    plan['commit'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    plan['worktree_dirty'] = bool(subprocess.check_output(['git','status','--porcelain','--untracked-files=normal'],cwd=ROOT,text=True).strip())
    plan['jobs'] = jobs(plan)
    save(path, plan)
    digest = sha256(path.read_bytes()).hexdigest()
    (directory/'plan.sha256').write_text(digest+'\n')
    return digest


def verify(directory, *, check_sources=True):
    directory = Path(directory)
    raw = (directory/'plan.json').read_bytes()
    if sha256(raw).hexdigest() != (directory/'plan.sha256').read_text().strip():
        raise ValueError('Frozen plan hash mismatch')
    plan = json.loads(raw)
    validate(plan, technical=plan['suite'] in ('smoke', 'calibration'))
    if plan['jobs'] != jobs(plan):
        raise ValueError('Job enumeration differs from deterministic plan')
    if check_sources and plan['source_sha256'] != source_hashes():
        raise ValueError('Executable source hashes differ from frozen plan')
    if check_sources and plan['runtime_versions'] != runtime_versions():
        raise ValueError('Python/dependency versions differ from frozen plan')
    return plan
