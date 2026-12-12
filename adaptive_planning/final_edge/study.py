"""Fair paired execution over measured potential outcomes or real signed TCP."""

from dataclasses import asdict, dataclass
import json
from time import perf_counter_ns, process_time_ns, time

import numpy as np

from .. import ba_transport
from ..ba_experiment import dump
from ..resilient_tasks.runner import LedgerAudit, parameters, settle, summarize
from ..resilient_tasks.scenario import Network as AnalyticNetwork, Outcome
from ..ridge_statistics import WIDTHS
from ..verified_tasks.decks import DeckAuthority, canonical_hash, generate
from ..verified_tasks.execution import audited_ledger, releases
from ..verified_tasks.transport import live
from ..verified_tasks.workload import Catalogue
from .policies import make_policy
from .scenario import HORIZON, LAST_RELEASE, Network, Reservoir, exposure, requests


@dataclass(frozen=True)
class Campaign:
    horizon: int
    last_release: int
    requests: object
    network: object
    reservoir: object


DEFAULT = Campaign(HORIZON, LAST_RELEASE, requests,
                   lambda block, replicas: Network(block['seed'], block['mode'], replicas),
                   lambda probes, block: Reservoir(probes))


def models(probes, campaign=DEFAULT):
    historical, setup = parameters()
    calibration = dict(historical, observations=[*historical['observations'], *probes])
    return calibration, dict(setup, horizon=campaign.horizon, last_release=campaign.last_release)


def score(block, method, variant, policy, quality, log, timings):
    row = summarize(block, method, policy, quality, log, timings)
    row['variant'] = variant
    if hasattr(policy, 'mode_counts'):
        row['numerical_modes'] = policy.mode_counts
    return row


def replay(block, data, probes, policies, *, analytic=False, rosters=None, factory=make_policy, campaign=DEFAULT):
    seed, replicas = block['seed'], block['workers']//4
    calibration, setup = models(probes, campaign)
    catalogue = Catalogue(seed, campaign.requests(seed, replicas), data)
    quality = catalogue.quality_table(test=True)
    arrivals = releases(catalogue.jobs.values())
    world = campaign.network(block, replicas)
    surrogate = AnalyticNetwork(seed, replicas, block['mode'] == 'bursty')
    quotes = {int(w): amount for w, amount in calibration['reserve'].items()}
    reservoir = campaign.reservoir(probes, block)
    uniforms = np.random.default_rng([seed, 772500]).random((campaign.horizon, len(WIDTHS)))
    tape = []
    for slot in range(1, campaign.horizon+1):
        context, roster, truth = world.slot(slot)
        if rosters is not None:
            roster = rosters[slot-1]
        if analytic:
            options = surrogate.potential(slot, roster, truth, quotes)
        else:
            severity = exposure(truth, roster)
            options = {w: reservoir.sample(context, w, severity, uniform)
                       for w, uniform in zip(WIDTHS, uniforms[slot-1], strict=True)}
        tape.append((context, roster, options))
    results = []
    for method, variant in policies:
        scheduler = factory(block['budget'], calibration, setup, method, variant)
        trace, elapsed = [], []
        for slot, (context, roster, options) in enumerate(tape, 1):
            scheduler.begin(slot, arrivals[slot])
            start = perf_counter_ns()
            action = scheduler.choose(slot, context, roster)
            elapsed.append(perf_counter_ns()-start)
            limit = scheduler.cap(slot, action)
            room = limit-sum(scheduler.spent.values())
            if not 0 <= room <= block['budget']:
                raise ValueError('Replay violated the common episode ceiling')
            raw = options[action.width] if action else Outcome(False, 0, 0.)
            censored = raw.bill > room
            outcome = Outcome(raw.accepted and not censored, min(room, raw.bill), raw.elapsed)
            validation = quality[action.job, action.width][0] if outcome.accepted and action.finish else None
            settle(scheduler, action, context, roster, outcome, censored, validation)
            trace.append(dict(choice=asdict(action) if action else None, accepted=outcome.accepted, censored=censored,
                              bytes=outcome.bill, elapsed_s=outcome.elapsed))
        results.append(score(block, method, variant, scheduler, lambda j, w: quality[j, w], trace, elapsed))
    return results


def paired_tcp(block, state, data, probes, policies, signature, *, factory=make_policy, campaign=DEFAULT,
               measure_cpu=False):
    seed, budget = block['seed'], block['budget']
    calibration, setup = models(probes, campaign)
    deck = state/'decks'/f'{seed}.json'
    if not deck.exists():
        generate(deck.parent, seed, horizon=campaign.horizon)
    authority = DeckAuthority(deck, horizon=campaign.horizon)
    catalogue = Catalogue(seed, campaign.requests(seed), data)
    arrivals = releases(catalogue.jobs.values())
    network = campaign.network(block, 1)
    surrogate = AnalyticNetwork(seed, 1, block['mode'] == 'bursty')
    quotes = {int(w): amount for w, amount in calibration['reserve'].items()}
    rng = np.random.default_rng([seed, 20702])
    order = rng.permutation(len(policies))
    ba_transport.install()
    ba_transport.install_https()
    series = []
    for pos in order:
        method, variant = policies[pos]
        path = state/'tcp'/f'{seed}_{method}'
        summary = path/'summary.json'
        identity = canonical_hash([signature, block, method, variant, authority.digest])
        if summary.exists():
            previous = json.loads(summary.read_text())
            if previous['identity'] != identity:
                raise ValueError('Preserve the previous experiment in a different state directory')
            series.append(previous)
            continue
        if path.exists():
            path.rename(path.with_name(f'{path.name}.interrupted-{int(time())}'))
        scheduler = factory(budget, calibration, setup, method, variant)
        witnesses, fitted, journal, times = {}, {}, [], []
        choice_cpu, planner_cpu = [], 0
        with live(path, authority, catalogue, budget, state, management_timeout=45.) as bench, (
            path/'rounds.jsonl').open('w') as stream:
            for slot in range(1, campaign.horizon+1):
                context, _, truth = network.slot(slot)
                roster = tuple(sorted(authority.rosters[slot-1]))
                dispatch_cpu = process_time_ns() if measure_cpu else 0
                scheduler.begin(slot, arrivals[slot])
                start = perf_counter_ns()
                cpu = process_time_ns() if measure_cpu else 0
                choice = scheduler.choose(slot, context, roster)
                if measure_cpu:
                    choice_cpu.append(process_time_ns()-cpu)
                times.append(perf_counter_ns()-start)
                cap, validation, analytical_outcome = scheduler.cap(slot, choice), None, None
                if measure_cpu:
                    planner_cpu += process_time_ns()-dispatch_cpu
                if choice is None:
                    bench.skip(slot, cap)
                    row = dict(accepted=False, censored=False, bytes=0, elapsed_s=0.)
                else:
                    job, width = choice.job, choice.width
                    analytical_outcome = surrogate.potential(slot, roster, truth, quotes)[width]
                    row, witness = bench.attempt(slot, job, width, truth, cap, path)
                    if row['accepted']:
                        if choice.finish:
                            prior = witnesses[job, width, choice.partner]
                            validation = catalogue.calculate(job, width, prior, witness, test=False)
                            fitted[job, width] = prior, witness
                        witnesses[job, width, roster] = witness
                feedback_cpu = process_time_ns() if measure_cpu else 0
                settle(scheduler, choice, context, roster, Outcome(row['accepted'], row['bytes'], row['elapsed_s']),
                       row['censored'], validation)
                if measure_cpu:
                    planner_cpu += process_time_ns()-feedback_cpu
                entry = dict(row, slot=slot, context=context, roster=list(roster), prefix_cap=cap,
                             choice=asdict(choice) if choice else None, price=scheduler.price,
                             validation_completion=validation, exposure=exposure(truth, roster),
                             analytic=asdict(analytical_outcome) if analytical_outcome else None)
                if measure_cpu:
                    entry.update(choose_cpu_ns=choice_cpu[-1], choose_wall_ns=times[-1])
                journal.append(entry)
                stream.write(json.dumps(entry, allow_nan=False)+'\n')
                stream.flush()
        verifier = factory(budget, calibration, setup, method, variant)
        ledger = audited_ledger(path, journal, authority, catalogue, LedgerAudit(verifier, journal), budget)
        row = score(block, method, variant, scheduler,
                    lambda j, w: catalogue.calculate(j, w, *fitted[j, w], test=True), journal, times)
        row.update(ledger=ledger, identity=identity, deck_sha256=authority.digest)
        if measure_cpu:
            row.update(planner_cpu_ms=planner_cpu/1e6, choose_cpu_ms=sum(choice_cpu)/1e6,
                       choose_cpu_p95_ms=float(np.percentile(choice_cpu, 95))/1e6)
        dump(summary, row)
        print(seed, method, variant, row['done'], row['requests'], row['bytes'], row['network_rejections'], flush=True)
        series.append(row)
    return series
