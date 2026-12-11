"""Reproduce the matched evaluation of resource-constrained verified tasks."""

import argparse
import fcntl
from hashlib import sha256
import json
from pathlib import Path

from .. import ba_transport
from ..ba_experiment import dump, sources
from .decks import DeckAuthority, canonical_hash, generate
from .execution import METHODS, replay_episode, tcp_episode
from .replay import Reservoir, task_instance
from .workload import Catalogue, requests


DATA = Path(__file__).with_name('data')
USPS_SHA256 = {
    'usps.bz2': '3771e9dd6ba685185f89867b6e249233dd74652389f263963b3b741e994b034f',
    'usps.t.bz2': 'a9c0164e797d60142a50604917f0baa604f326e9a689698763793fa5d12ffc4e',
}


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def run(args):
    original = load(DATA/'benchmark_plan.json')
    calibration, setup = load(DATA/'calibration.json'), load(DATA/'setup.json')
    stage = 'live' if args.mode == 'tcp' else 'replay'
    blocks = [b for b in original[stage] if args.seed is None or b['seed'] in args.seed]
    if args.limit is not None:
        blocks = blocks[:args.limit]
    if not blocks:
        raise ValueError('No benchmark trace matched the requested seed or limit')
    methods = tuple(args.policy or ('exact_pd',))
    usps = args.usps_dir.resolve()
    for name, digest in USPS_SHA256.items():
        path = usps/name
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Expected the published dataset with matching SHA-256 at {path}')
    state = args.state.resolve()
    state.mkdir(parents=True, exist_ok=True)
    signature = dict(blocks=blocks, methods=list(methods), mode=args.mode, base_plan=original['plan_sha256'],
                     source=sources(), dataset=USPS_SHA256, calibration=canonical_hash(calibration), setup=canonical_hash(setup))
    run_key = canonical_hash(signature)
    ice = state/f'{args.mode}_plan.json'
    if ice.exists() and load(ice) != signature:
        raise ValueError('Use a new state directory for a different invocation')
    if not ice.exists():
        dump(ice, signature)
    if args.mode == 'tcp':
        ba_transport.install()
        ba_transport.install_https()
    else:
        shift = load(DATA/'shift.json')['rows']
        donors = [Reservoir(calibration['observations']), Reservoir([r for r in shift if r['slot'] > original['horizon']//2])]
    results = []
    for block in blocks:
        seed, budget, scenario = (block[k] for k in ('seed', 'budget', 'scenario'))
        if args.mode == 'tcp':
            generate(state/'decks', seed)
            authority = DeckAuthority(state/'decks'/f'{seed}.json')
            catalogue = Catalogue(seed, requests(seed), usps)
        else:
            instance = task_instance(seed, scenario, donors, usps)
        order = [m for m in block.get('order', methods) if m in methods]
        for method in order:
            if args.mode == 'tcp':
                result = tcp_episode(state, block, calibration, setup, method, authority, catalogue, run_key)
            else:
                result = dict(**block, policy=method, **replay_episode(instance, budget, calibration, setup, method))
            results.append(result)
            print(json.dumps({k: result[k] for k in ('seed', 'policy', 'budget', 'done', 'requests', 'bytes', 'test_loss')}), flush=True)
    dump(state/f'{args.mode}_results.json', dict(plan_sha256=run_key, results=results))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('replay', 'tcp'))
    parser.add_argument('--usps-dir', type=Path, required=True)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--seed', type=int, action='append')
    parser.add_argument('--policy', choices=METHODS, action='append')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if args.policy is not None and len(set(args.policy)) != len(args.policy):
        parser.error('--policy must be unique')
    state = args.state.resolve()
    state.mkdir(parents=True, exist_ok=True)
    with (state/f'{args.mode}.lock').open('w') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('This benchmark is already running in the requested state directory')
        run(args)


if __name__ == '__main__':
    main()
