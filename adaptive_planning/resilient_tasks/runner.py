"""Common causal dispatcher for abstract traces and signed TCP execution."""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import perf_counter_ns, time

from ..ba_experiment import dump
from ..verified_tasks.__main__ import DATA, USPS_SHA256, load
from ..verified_tasks.decks import DeckAuthority, HORIZON, canonical_hash, generate
from ..verified_tasks.estimates import BASE_WIDTH
from ..verified_tasks.execution import audited_ledger, policy, releases, result
from ..verified_tasks.transport import live
from ..verified_tasks.workload import Catalogue
from .legacy import LegacyWindows
from .policy import ResilientScheduler
from .scenario import Network, Outcome, jobs


CHANNEL_TESTS = {
    'no_delay': {'lag': False},
    'no_heterogeneity': {'heterogeneous': False},
    'single_bill': {'split_bills': False},
}


def parameters():
    return load(DATA/'calibration.json'), load(DATA/'setup.json')


def checked_data(path):
    for name, digest in USPS_SHA256.items():
        if sha256((path/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Unexpected dataset digest for {name}')
    return path


def controller(budget, calibration, setup, method, configs):
    if method == 'legacy16':
        return LegacyWindows(budget, calibration, setup)
    if method == 'fixed_same_prefix':
        return ResilientScheduler(budget, calibration, setup, configs['fixed'], common_pacing=True)
    if method == 'pooled_point':
        return ResilientScheduler(budget, calibration, setup, configs['no_bonus'], heterogeneous=False)
    if method in CHANNEL_TESTS:
        return ResilientScheduler(budget, calibration, setup, configs['full'], **CHANNEL_TESTS[method])
    if method in configs:
        return ResilientScheduler(budget, calibration, setup, configs[method])
    return policy(budget, calibration, setup, method)


def settle(scheduler, choice, context, roster, outcome, censored, loss):
    args = (choice, context, roster, outcome.accepted, outcome.bill, censored, loss)
    if isinstance(scheduler, ResilientScheduler):
        scheduler.settle_observed(*args, outcome.elapsed)
    else:
        scheduler.settle(*args)


def summarize(block, method, scheduler, quality, log, times):
    measured = result(scheduler, quality, log, times)
    metrics = {k: v for k, v in measured.items() if k != 'rows'}
    metrics['choose_ms'] = sum(times)/1e6
    metrics['base_attempts'] = sum(bool(r['choice']) and r['choice']['width'] == BASE_WIDTH for r in log)
    metrics['network_rejections'] = metrics['rejected']-metrics['censored']
    metrics['failed_bytes'] = sum(r['bytes'] for r in log if not r['accepted'])
    metrics['mean_attempt_s'] = mean((r['elapsed_s'] for r in log if r['choice'])) if metrics['attempts'] else 0.
    if isinstance(scheduler, ResilientScheduler):
        metrics.update(skipped_with_offer=scheduler.skipped_with_offer, reserve_mean=scheduler.reserve_sum/HORIZON,
                       blocked_extras=scheduler.blocked_extras, fallbacks=scheduler.fallbacks,
                       exact_states=scheduler.exact_states)
    elif method == 'cp_sat':
        metrics.update(cp_calls=scheduler.optimizations, cp_optimal=scheduler.optimal)
    return dict(block, policy=method, **metrics)


def replay(block, data, methods, configs):
    seed, nodes, load_level = (block[k] for k in ('seed', 'workers', 'load'))
    calibration, setup = parameters()
    catalogue = Catalogue(seed, jobs(seed, load_level), data)
    quality = catalogue.quality_table(test=True)
    arrivals = releases(catalogue.jobs.values())
    network = Network(seed, nodes//4, block['shift'])
    quotes = {int(w): amount for w, amount in calibration['reserve'].items()}
    frames = []
    for slot in range(1, HORIZON+1):
        context, roster, world = network.slot(slot)
        frames.append((context, roster, network.potential(slot, roster, world, quotes)))
    reference = sum(not outcomes[BASE_WIDTH].accepted for _, _, outcomes in frames)/HORIZON
    results = []
    for method in methods:
        scheduler = controller(block['budget'], calibration, setup, method, configs)
        trace, times = [], []
        for slot, (context, roster, potential) in enumerate(frames, 1):
            scheduler.begin(slot, arrivals[slot])
            start = perf_counter_ns()
            action = scheduler.choose(slot, context, roster)
            times.append(perf_counter_ns()-start)
            cap = scheduler.cap(slot, action)
            room = cap-sum(scheduler.spent.values())
            assert 0 <= room <= block['budget']
            observed = potential[action.width] if action else Outcome(False, 0, 0.)
            censored = observed.bill > room
            outcome = Outcome(observed.accepted and not censored, min(room, observed.bill), observed.elapsed)
            loss = quality[action.job, action.width][0] if outcome.accepted and action.finish else None
            settle(scheduler, action, context, roster, outcome, censored, loss)
            trace.append(dict(choice=asdict(action) if action else None, accepted=outcome.accepted, censored=censored,
                              bytes=outcome.bill, elapsed_s=outcome.elapsed))
        results.append(summarize(dict(block, base_potential_reject_fraction=reference), method,
                                 scheduler, lambda j, w: quality[j, w], trace, times))
    return results


class LedgerAudit:
    """Replay the same recorded latency feedback through the existing independent verifier."""

    def __init__(self, scheduler, trace):
        self.scheduler, self.trace = scheduler, trace

    def __getattr__(self, key):
        return getattr(self.scheduler, key)

    def settle(self, choice, context, roster, accepted, cost, censored, loss):
        elapsed = self.trace[self.scheduler.slot-1]['elapsed_s']
        settle(self.scheduler, choice, context, roster, Outcome(accepted, cost, elapsed), censored, loss)


def tcp(state, block, data, methods, configs, plan_digest):
    from .. import ba_transport

    calibration, setup = parameters()
    seed, budget = block['seed'], block['budget']
    deck = state/'decks'/f'{seed}.json'
    if not deck.exists():
        generate(deck.parent, seed)
    authority = DeckAuthority(deck)
    catalogue = Catalogue(seed, jobs(seed, block['load']), data)
    arrivals = releases(catalogue.jobs.values())
    network = Network(seed, 1, block['shift'])
    ba_transport.install()
    ba_transport.install_https()
    series = []
    for method in methods:
        path = state/'tcp'/f'{seed}_{method}'
        summary = path/'summary.json'
        identity = canonical_hash([plan_digest, block, asdict(configs[method]) if method in configs else method])
        if summary.exists():
            saved = load(summary)
            if saved['identity'] != identity:
                raise ValueError('Use a new directory when changing an episode')
            series.append(saved)
            continue
        if path.exists():
            path.rename(path.with_name(f'{path.name}.interrupted-{int(time())}'))
        scheduler = controller(budget, calibration, setup, method, configs)
        fitted, witnesses, trace, times = {}, {}, [], []
        # Host-side orchestration can contend with other admitted experiments.
        # The receipt itself keeps the original PROFILE execution deadline.
        with live(path, authority, catalogue, budget, state, management_timeout=45.) as bench, (path/'rounds.jsonl').open('w') as stream:
            for slot in range(1, HORIZON+1):
                context, _, world = network.slot(slot)
                roster = tuple(sorted(authority.rosters[slot-1]))
                scheduler.begin(slot, arrivals[slot])
                start = perf_counter_ns()
                choice = scheduler.choose(slot, context, roster)
                times.append(perf_counter_ns()-start)
                cap, loss = scheduler.cap(slot, choice), None
                if choice is None:
                    bench.skip(slot, cap)
                    row = dict(accepted=False, censored=False, bytes=0, elapsed_s=0.)
                else:
                    job, width = choice.job, choice.width
                    row, witness = bench.attempt(slot, job, width, world, cap, path)
                    if row['accepted']:
                        if choice.finish:
                            prior = witnesses[job, width, choice.partner]
                            loss = catalogue.calculate(job, width, prior, witness, test=False)
                            fitted[job, width] = prior, witness
                        witnesses[job, width, roster] = witness
                settle(scheduler, choice, context, roster, Outcome(row['accepted'], row['bytes'], row['elapsed_s']),
                       row['censored'], loss)
                entry = dict(row, slot=slot, context=context, roster=list(roster), prefix_cap=cap,
                             choice=asdict(choice) if choice else None, price=scheduler.price,
                             validation_completion=loss, outage=list(world['down_roles']))
                trace.append(entry)
                stream.write(json.dumps(entry, allow_nan=False)+'\n')
                stream.flush()
        verify = controller(budget, calibration, setup, method, configs)
        ledger = audited_ledger(path, trace, authority, catalogue, LedgerAudit(verify, trace), budget)
        saved = summarize(block, method, scheduler,
                          lambda j, w: catalogue.calculate(j, w, *fitted[j, w], test=True), trace, times)
        saved.update(deck_sha256=authority.digest, identity=identity, ledger=ledger)
        dump(summary, saved)
        print(json.dumps({k: saved[k] for k in ('seed', 'policy', 'done', 'requests', 'bytes', 'network_rejections')}),
              flush=True)
        series.append(saved)
    return series
