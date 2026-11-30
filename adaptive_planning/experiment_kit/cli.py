"""Operator commands for the physical kit. Importing this module opens no network."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

from . import VERSION
from .methods import ABLATIONS, REGISTRY, registry
from .plans import HORIZONS, canonical, create, freeze, save, source_hashes, verify,runtime_versions
from ..paths import ROOT


def read_json(path):
    return json.loads(Path(path).read_text()) if path else None


def readiness(require_chrony=False):
    import web3
    import eth_tester
    import py_ecc
    import scipy
    from .. import __version__
    if sys.version_info[:2] != (3, 13) or __version__ != VERSION:
        raise ValueError('Expected Python 3.13 and kit '+VERSION)
    result = dict(version=__version__, python=platform.python_version(), platform=platform.platform(),
                  cpu_count=os.cpu_count(), free_disk_bytes=shutil.disk_usage(ROOT).free,
                  source_digest=sha256(canonical(source_hashes())).hexdigest(),
                  runtime_versions=runtime_versions(),
                  dependencies=dict(web3=web3.__version__, eth_tester=eth_tester.__version__,
                                    py_ecc=py_ecc.__version__, scipy=scipy.__version__))
    if require_chrony:
        tracking = subprocess.check_output(['chronyc', 'tracking'], text=True, timeout=10)
        match = re.search(r'System time\s*:\s*([0-9.]+)', tracking)
        if not match or float(match.group(1)) > .005 or not re.search(r'Leap status\s*:\s*Normal', tracking):
            raise ValueError('Clock not synchronized within 5 ms')
        result['chrony'] = tracking
    return result


def plan_options(parser, *, technical=False):
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--methods', nargs='+', default=['finite_service'] if technical else None, required=not technical)
    parser.add_argument('--seeds', nargs='+', type=int, default=[933001] if technical else None, required=not technical)
    parser.add_argument('--blocks', type=int, default=1 if technical else None, required=not technical)
    parser.add_argument('--horizon', type=int, choices=None if technical else HORIZONS, default=2 if technical else None, required=not technical)
    parser.add_argument('--byte-budget', type=int, default=20_000_000 if technical else None, required=not technical)
    parser.add_argument('--rho', type=float, default=.7 if technical else None, required=not technical)
    parser.add_argument('--hidden', type=int, default=32 if technical else None, required=not technical)
    parser.add_argument('--partition', choices=['iid', 'non_iid'], default='iid' if technical else None, required=not technical)
    parser.add_argument('--contexts', type=int, default=2)
    parser.add_argument('--learning-rate', type=float)
    parser.add_argument('--suite', choices=['core', 'ablations'], default='core')
    parser.add_argument('--network-mode', choices=['natural', 'controlled'])
    parser.add_argument('--network-config', type=Path)
    parser.add_argument('--delay-ms', nargs=2, type=float)
    parser.add_argument('--bandwidth-MBps', dest='bandwidth', nargs=2, type=float)
    parser.add_argument('--client-bandwidth-factors', nargs=4, type=float)
    parser.add_argument('--client-compute-delay-s', nargs=4, type=float)
    parser.add_argument('--transient-probability', type=float)
    parser.add_argument('--transient-duration-s', nargs=2, type=float)
    parser.add_argument('--transient-roles', nargs='+')
    parser.add_argument('--outages-json', type=Path)
    parser.add_argument('--phases-json', type=Path)
    parser.add_argument('--profiles-json', type=Path)
    parser.add_argument('--controller-params-json', type=Path)
    parser.add_argument('--placement', type=Path, help='Existing BA placement.json; TLS/key paths are reused')


def make_plan(args, suite=None):
    from .environment import DEFAULT_NETWORK
    import copy
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError('Plan destination must be new or empty')
    methods = list(args.methods)
    if methods == ['all']:
        methods = list(ABLATIONS) if args.suite == 'ablations' else list(REGISTRY)
    network = copy.deepcopy(DEFAULT_NETWORK)
    supplied = read_json(args.network_config)
    if supplied:
        network.update(supplied)
    if args.network_mode:
        network['mode'] = args.network_mode
    for field, value in [('delay_ms', args.delay_ms), ('bandwidth_MBps', args.bandwidth),
                         ('client_bandwidth_factors', args.client_bandwidth_factors),
                         ('client_compute_delay_s', args.client_compute_delay_s),
                         ('outages', read_json(args.outages_json)), ('phases', read_json(args.phases_json))]:
        if value is not None:
            network[field] = value
    for field, value in [('probability', args.transient_probability),
                         ('duration_s', args.transient_duration_s), ('roles', args.transient_roles)]:
        if value is not None:
            network['transient'][field] = value
    placement = read_json(args.placement)
    plan = create(methods=methods, seeds=args.seeds, blocks=args.blocks, horizon=args.horizon,
                  byte_budget=args.byte_budget, rho=args.rho, hidden=args.hidden, partition=args.partition,
                  suite=suite or args.suite, network=network, profiles=read_json(args.profiles_json),
                  controller_params=read_json(args.controller_params_json), placement=placement,
                  control=placement.get('control') if placement else None,
                  contexts=args.contexts, learning_rate=args.learning_rate)
    save(args.out/'plan.json', plan)
    return dict(plan=str(args.out/'plan.json'), frozen=False, jobs=len(methods)*len(args.seeds)*args.blocks)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('methods')
    q = sub.add_parser('readiness'); q.add_argument('--require-chrony', action='store_true')
    q = sub.add_parser('plan'); plan_options(q)
    q = sub.add_parser('smoke'); plan_options(q, technical=True)
    q = sub.add_parser('calibration-plan'); plan_options(q, technical=True)
    for cmd in ('freeze', 'verify', 'progress', 'stop', 'complete'):
        q = sub.add_parser(cmd); q.add_argument('--out', type=Path, required=True)
    q = sub.add_parser('run'); q.add_argument('--out', type=Path, required=True)
    q.add_argument('--resume', action='store_true'); q.add_argument('--round-limit', type=int)
    q = sub.add_parser('audit'); q.add_argument('--out', type=Path, required=True); q.add_argument('--allow-partial', action='store_true')
    q = sub.add_parser('export'); q.add_argument('--out', type=Path, required=True); q.add_argument('--dest', type=Path, required=True)
    q = sub.add_parser('upload'); q.add_argument('--archive', type=Path, required=True)
    q.add_argument('--tag', required=True); q.add_argument('--title', default='Raw OCP-FL experiment data')
    q.add_argument('--target', help='Exact code commit; defaults to the current checkout HEAD')
    args = p.parse_args(argv)
    if args.command == 'methods':
        result = dict(methods=registry(), ablations=list(ABLATIONS), history='Joint and BA source retained; excluded from core')
    elif args.command == 'readiness':
        result = readiness(args.require_chrony)
    elif args.command in ('plan', 'smoke', 'calibration-plan'):
        if args.command == 'calibration-plan':
            args.methods = ['fixed_economy', 'fixed_repair', 'fixed_reserve']
        result = make_plan(args, suite={'smoke': 'smoke', 'calibration-plan': 'calibration'}.get(args.command))
        if args.command == 'smoke':
            from .runner import run
            freeze(args.out); result = run(args.out)
    elif args.command == 'freeze':
        result = dict(sha256=freeze(args.out))
    elif args.command == 'verify':
        plan = verify(args.out); result = dict(verified=True, jobs=len(plan['jobs']), commit=plan['commit'])
    elif args.command == 'run':
        from .runner import run
        result = run(args.out, resume=args.resume, round_limit=args.round_limit)
    elif args.command in ('progress', 'stop', 'complete'):
        from .runner import progress, stop
        result = stop(args.out) if args.command == 'stop' else progress(args.out)
        if args.command == 'complete' and not result['complete']:
            print(json.dumps(result, ensure_ascii=False, indent=2)); return 2
    elif args.command == 'audit':
        from .audit import audit
        result = audit(args.out, allow_partial=args.allow_partial)
    elif args.command == 'export':
        from .audit import raw_export
        result = raw_export(args.out, args.dest)
    elif args.command == 'upload':
        if not args.archive.is_file():
            raise ValueError('Archive missing')
        if args.tag == 'v0.10.0-rc.1':
            raise ValueError('Use a separate new data-release tag; do not modify the code release')
        # Existing releases are never overwritten or populated with new data.
        repo = 'Marypvlva/ocp-fl-pd-linucb'
        probe = subprocess.run(['gh', 'release', 'view', args.tag, '--repo', repo], capture_output=True, text=True)
        if probe.returncode == 0:
            raise ValueError('Release already exists; choose a fresh data tag')
        output = subprocess.check_output(['gh', 'release', 'create', args.tag, str(args.archive),
            '--repo', repo, '--draft', '--title', args.title,
            '--target', args.target or subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            '--notes', 'Unfiltered raw experimental data. No effectiveness conclusions.'], text=True)
        result = dict(draft_release=output.strip())
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
