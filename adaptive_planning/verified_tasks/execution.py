"""Run and audit the verified task queue over measured replays or real TCP."""

from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
from statistics import mean
from time import perf_counter_ns, time

import numpy as np

from .. import submodel
from ..ba_experiment import dump
from ..experiment_kit.audit import ledger_audit
from ..ridge_statistics import make_task
from .decks import HORIZON, canonical_hash
from .policy import Scheduler
from .transport import live
from .workload import UNIFORM_LOSS, network


METHODS = ('exact_pd', 'edf', 'rtdeepiot', 'cp_sat')


def policy(budget, calibration, setup, method):
    if method == 'exact_pd':
        return Scheduler(budget, calibration, setup)
    if method not in METHODS:
        raise ValueError(f'Unknown policy {method}')
    from .baselines import ExternalScheduler

    return ExternalScheduler(budget, calibration, method, setup)


def releases(jobs):
    by_slot = defaultdict(list)
    for job in jobs:
        by_slot[job.start].append(job)
    return by_slot


def result(scheduler, values, trace, elapsed_ns):
    jobs = []
    for state in scheduler.jobs.values():
        width = state.best_width
        val, test = values(state.job.id, width) if width is not None else (UNIFORM_LOSS, UNIFORM_LOSS)
        if abs(state.best_loss-val) > 1e-10:
            raise ValueError('The selected model changed after settlement')
        jobs.append(dict(job=state.job.id, width=width, deadline=state.job.deadline, domain=state.job.domain,
                         validation_loss=val, test_loss=test))
    selected = [r for r in trace if r['choice'] is not None]
    outcomes = [None if r['choice'] is None else tuple(r['choice'][key] for key in ('job', 'width', 'partner', 'fund'))
                for r in trace]
    return dict(test_loss=mean(r['test_loss'] for r in jobs), val_loss=mean(r['validation_loss'] for r in jobs),
                done=sum(r['width'] is not None for r in jobs), requests=len(jobs), rows=jobs,
                bytes=sum(scheduler.spent.values()), spent_by_fund=scheduler.spent, decisions=len(trace),
                attempts=len(selected), accepted=sum(r['accepted'] for r in selected),
                rejected=sum(not r['accepted'] for r in selected), censored=sum(r['censored'] for r in selected),
                choose_p95_ms=float(np.quantile(elapsed_ns, .95))/1e6, trace_sha256=canonical_hash(outcomes))


def replay_episode(instance, budget, calibration, setup, method):
    jobs, quality, tape = instance
    arrivals = releases(jobs)
    scheduler = policy(budget, calibration, setup, method)
    trace, elapsed = [], []
    for slot, (context, roster, possible) in enumerate(tape, 1):
        scheduler.begin(slot, arrivals[slot])
        started = perf_counter_ns()
        choice = scheduler.choose(slot, context, roster)
        elapsed.append(perf_counter_ns()-started)
        cost, accepted, censored, loss = 0, False, False, None
        if choice is not None:
            ok, bill = possible[choice.width]
            room = scheduler.cap(slot, choice)-sum(scheduler.spent.values())
            cost, censored = min(bill, room), bill > room
            accepted = ok and not censored
            if choice.finish and accepted:
                loss = quality[choice.job, choice.width][0]
        scheduler.settle(choice, context, roster, accepted, cost, censored, loss)
        trace.append(dict(choice=asdict(choice) if choice else None, accepted=accepted, censored=censored))
    return result(scheduler, lambda job, width: quality[job, width], trace, elapsed)


def audited_ledger(directory, trace, authority, catalogue, scheduler, budget):
    ledger = ledger_audit(directory/'budget.sqlite')
    if (ledger['spent'] != sum(r['bytes'] for r in trace) or ledger['limit'] != budget
            or ledger['reserved'] or len(trace) != len(authority.tickets)):
        raise ValueError('The episode does not reconcile to a settled ledger')
    arrivals = releases(catalogue.jobs.values())
    witnesses = {}
    for slot, row in enumerate(trace, 1):
        scheduler.begin(slot, arrivals[slot])
        ticket = authority.tickets[slot-1]
        roster = tuple(sorted(authority.authorize(ticket, slot, 4)))
        if row['slot'] != slot or tuple(row['roster']) != roster:
            raise ValueError('The trace roster differs from the accepted certificate')
        choice = scheduler.choose(slot, row['context'], roster)
        cap = scheduler.cap(slot, choice)
        if row['choice'] != (asdict(choice) if choice else None) or row['prefix_cap'] != cap:
            raise ValueError('Logged dispatch differs from causal replay')
        if choice is not None:
            job, width = choice.job, choice.width
            model = catalogue.model(job, width)
            task = make_task(ticket, catalogue.configuration(job, width), model, partition=catalogue.parts[job])
            if task != row['task'] or submodel.proof_session(row['wire_session'], task).hex() != row['proof_session']:
                raise ValueError('Receipt does not bind to the certified request')
            if row['accepted']:
                saved = np.load(directory/f'receipt_{slot:03}.npy', allow_pickle=False)
                if sha256(saved.astype('<i8', copy=False).tobytes()).hexdigest() != row['digest']:
                    raise ValueError('Invalid receipt digest')
                if choice.finish:
                    first = witnesses[job, width, choice.partner]
                    cal = catalogue.calculate(job, width, first, saved, test=False)
                    if abs(cal-row['validation_completion']) > 1e-10:
                        raise ValueError('The quality feedback does not match the two verified parts')
                witnesses[job, width, roster] = saved
        scheduler.settle(choice, row['context'], roster, row['accepted'], row['bytes'], row['censored'],
                         row['validation_completion'])
        if abs(scheduler.price-row['price']) > 1e-10:
            raise ValueError('Dual update differs from causal replay')
    return ledger


def tcp_episode(state, block, calibration, setup, method, authority, catalogue, plan_hash):
    seed, scenario, budget = (block[k] for k in ('seed', 'scenario', 'budget'))
    directory = state/'tcp'/f'{seed}_{method}'
    summary = directory/'summary.json'
    if summary.exists():
        saved = json.loads(summary.read_text())
        if saved['plan_sha256'] != plan_hash:
            raise ValueError('Use a new state directory for a different protocol')
        return saved
    if directory.exists():
        directory.rename(directory.with_name(f'{directory.name}.interrupted-{int(time())}'))
    scheduler = policy(budget, calibration, setup, method)
    arrivals = releases(catalogue.jobs.values())
    trace, elapsed, receipts, fitted = [], [], {}, {}
    with live(directory, authority, catalogue, budget, state) as bench, (directory/'rounds.jsonl').open('w') as stream:
        for slot in range(1, HORIZON+1):
            context, world = network(seed, slot, scenario)
            roster = tuple(sorted(authority.rosters[slot-1]))
            scheduler.begin(slot, arrivals[slot])
            started = perf_counter_ns()
            choice = scheduler.choose(slot, context, roster)
            elapsed.append(perf_counter_ns()-started)
            cap = scheduler.cap(slot, choice)
            loss = None
            if choice is None:
                bench.skip(slot, cap)
                observed = dict(accepted=False, censored=False, bytes=0, elapsed_s=0.)
            else:
                job, width = choice.job, choice.width
                observed, witness = bench.attempt(slot, job, width, world, cap, directory)
                if observed['accepted']:
                    if choice.finish:
                        first = receipts[job, width, choice.partner]
                        loss = catalogue.calculate(job, width, first, witness, test=False)
                        fitted[job, width] = first, witness
                    receipts[job, width, roster] = witness
            scheduler.settle(choice, context, roster, observed['accepted'], observed['bytes'], observed['censored'], loss)
            row = dict(slot=slot, prefix_cap=cap, context=context, roster=list(roster), choice=asdict(choice) if choice else None,
                       validation_completion=loss, price=scheduler.price, **observed)
            trace.append(row)
            stream.write(json.dumps(row, allow_nan=False)+'\n')
            stream.flush()
    verifier = policy(budget, calibration, setup, method)
    ledger = audited_ledger(directory, trace, authority, catalogue, verifier, budget)
    summary_data = dict(**block, policy=method, ledger=ledger, plan_sha256=plan_hash, deck_sha256=authority.digest,
                        **result(scheduler, lambda j, w: catalogue.calculate(j, w, *fitted[j, w], test=True), trace, elapsed))
    dump(summary, summary_data)
    return summary_data
