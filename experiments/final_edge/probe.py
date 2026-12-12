"""Independent verified wire probes for calibrating the evaluator and all policies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import time

import numpy as np

from adaptive_planning import ba_transport
from adaptive_planning.ba_experiment import dump, tls_material
from adaptive_planning.experiment_kit.audit import ledger_audit
from adaptive_planning.final_edge.scenario import HORIZON, MODES, Network, exposure
from adaptive_planning.resilient_tasks.runner import checked_data, parameters
from adaptive_planning.resilient_tasks.scenario import Network as AnalyticNetwork
from adaptive_planning.verified_tasks.decks import DeckAuthority, generate
from adaptive_planning.verified_tasks.transport import live
from adaptive_planning.verified_tasks.workload import Catalogue, Request


PROBE_CAP = 22_000_000


def probe(args, *, horizon=HORIZON, network=Network, probe_cap=PROBE_CAP, widths=None):
    state, data, seed, mode = args
    directory = state/'probes'/str(seed)
    summary = directory/'measured.json'
    if summary.exists():
        return json.loads(summary.read_text())
    if directory.exists():
        directory.rename(directory.with_name(f'{directory.name}.interrupted-{int(time())}'))
    deck = state/'decks'/f'{seed}.json'
    if not deck.exists():
        generate(deck.parent, seed, horizon=horizon)
    authority = DeckAuthority(deck, horizon=horizon)
    jobs = [Request(i, i % 2, 1, horizon, samples, seed+i) for i, samples in enumerate((72, 128, 192))]
    catalogue = Catalogue(seed, jobs, data)
    world = network(seed, mode)
    analytic = AnalyticNetwork(seed, 1, mode == 'bursty')
    calibration, _ = parameters()
    quotes = {int(w): amount for w, amount in calibration['reserve'].items()}
    rng = np.random.default_rng([seed, 45921])
    widths = rng.permutation(widths if widths is not None else [64]*8+[128]*32+[256]*16+[384]*8)
    if len(widths) != horizon:
        raise ValueError('One preassigned probe per slot is required')
    ba_transport.install()
    ba_transport.install_https()
    tape = []
    with live(directory, authority, catalogue, probe_cap, state, management_timeout=45.) as bench, (
        directory/'rounds.jsonl').open('w') as stream:
        for slot, selected in enumerate(widths, 1):
            width = int(selected)
            context, _, truth = world.slot(slot)
            roster = tuple(sorted(authority.authorize(authority.tickets[slot-1], slot, 4)))
            job = int(rng.integers(len(jobs)))
            observed, witness = bench.attempt(slot, job, width, truth, probe_cap, directory)
            if observed['accepted']:
                assert sha256(witness.astype('<i8', copy=False).tobytes()).hexdigest() == observed['digest']
            simulated = analytic.potential(slot, roster, truth, quotes)[width]
            row = dict(observed, seed=seed, mode=mode, slot=slot, context=context, roster=list(roster), width=width,
                       exposure=exposure(truth, roster), analytic_accepted=simulated.accepted,
                       analytic_bytes=simulated.bill, samples=jobs[job].samples)
            tape.append(row)
            stream.write(json.dumps(row, allow_nan=False)+'\n')
            stream.flush()
    ledger = ledger_audit(directory/'budget.sqlite')
    if ledger['reserved'] or ledger['limit'] != probe_cap or sum(r['bytes'] for r in tape) != ledger['spent']:
        raise ValueError('Probe ledger does not reconcile')
    compact = [{k: row[k] for k in (
        'seed', 'mode', 'slot', 'context', 'roster', 'width', 'exposure', 'samples', 'accepted', 'bytes', 'elapsed_s',
        'censored', 'analytic_accepted', 'analytic_bytes')} for row in tape]
    dump(summary, compact)
    print(seed, mode, sum(r['accepted'] for r in compact), len(compact), ledger['spent'], flush=True)
    return compact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--usps-dir', type=Path, required=True)
    parser.add_argument('--processes', type=int, default=2)
    args = parser.parse_args()
    args.state.mkdir(parents=True, exist_ok=True)
    tls_material(args.state/'private_tls')
    data = checked_data(args.usps_dir)
    plan = json.loads(Path(__file__).with_name('plan.json').read_text())
    specs = [(args.state, data, seed, MODES[i % 2]) for i, seed in enumerate(plan['calibration']['seeds'])]
    with ProcessPoolExecutor(max_workers=args.processes) as pool:
        rows = [r for result in pool.map(probe, specs) for r in result]
    dump(args.state/'probes.json', dict(rows=rows, protocol=plan['calibration']))


if __name__ == '__main__':
    main()
