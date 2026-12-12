"""Audit the fixed comparison and compute matched inference by budget and network."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
from statistics import median

import numpy as np

from adaptive_planning.ba_experiment import dump, sources
from adaptive_planning.edge_factorial.scenario import CAMPAIGN, requests
from adaptive_planning.experiment_kit.audit import ledger_audit
from adaptive_planning.final_edge.scenario import exposure
from adaptive_planning.verified_tasks.decks import DeckAuthority, canonical_hash
from experiments.edge_architecture.design import blocks, plan
from experiments.edge_architecture.run import block_policies
from experiments.edge_factorial.analyse import gz_csv, holm, sign_test


METRICS = ('coverage', 'loss', 'mb', 'cpu_ms', 'p95_ms')
LABELS = {'lean': 'Lean', 'pooled_point': 'pooled_point', 'switch': 'Switch-PD', 'cp_sat': 'CP-SAT',
          'edf': 'EDF', 'aup_d': 'AUPD', 'resolving': 'Adaptive Re-Solving',
          'fedcompass': 'FedCompass', 'fedqueue': 'FedQueue'}


def read(path):
    return json.loads(path.read_text())


def metric(row):
    return (row['done']/row['requests'], row['test_loss'], row['bytes']/1e6,
            row.get('planner_cpu_ms', float('nan')), row['choose_p95_ms'])


def audit(state, protocol, frozen):
    probes = read(state/'probes.json')['rows']
    signed = {k: v for k, v in frozen.items() if k != 'signature'}
    if (canonical_hash(protocol) != signed['protocol'] or canonical_hash(probes) != signed['calibration']
            or canonical_hash(signed) != frozen['signature'] or canonical_hash(sources()) != signed['factory']
            or signed['policies'] != dict(protocol['candidates'], **protocol['controls'])):
        raise ValueError('Frozen panel identity failed')
    all_rows = []
    for case in blocks(protocol):
        seed, budget = case['seed'], case['budget']
        deck_path = state/'decks'/f'{seed}.json'
        authority = DeckAuthority(deck_path, horizon=protocol['horizon'])
        jobs = {j.id: j for j in requests(seed)}
        world = CAMPAIGN.network(case, 1)
        environment = [(c, tuple(sorted(roster)), exposure(truth, roster))
                       for t, roster in enumerate(authority.rosters, 1) for c, _, truth in [world.slot(t)]]
        for method, variant in block_policies(protocol, case):
            path = state/'tcp'/f'{seed}_{method}'
            row = read(path/'summary.json')
            trace = [json.loads(line) for line in (path/'rounds.jsonl').read_text().splitlines()]
            identity = canonical_hash([frozen['signature'], case, method, variant, authority.digest])
            ledger = ledger_audit(path/'budget.sqlite')
            if (identity != row['identity'] or row['deck_sha256'] != authority.digest
                    or any(row[k] != v for k, v in case.items()) or row['policy'] != method or row['variant'] != variant
                    or len(trace) != protocol['horizon'] or row['requests'] != len(jobs)
                    or ledger != row['ledger'] or ledger['limit'] != budget or ledger['reserved']
                    or ledger['spent'] != row['bytes']):
                raise ValueError(f'Corrupt pair, summary or byte ledger: {seed}/{method}')
            spent = 0
            attempts = successes = censored = 0
            slots_wall, slots_cpu = [], []
            for t, (e, expected) in enumerate(zip(trace, environment, strict=True), 1):
                if (e['context'], tuple(e['roster']), e['exposure']) != expected or e['slot'] != t:
                    raise ValueError(f'Network, context or signed roster diverged in {path} slot {t}')
                spent += e['bytes']
                if not 0 <= spent <= e['prefix_cap'] <= budget:
                    raise ValueError('Application charge exceeds slot or episode budget')
                if e['choice']:
                    job = jobs[e['choice']['job']]
                    if not job.start <= t <= job.deadline:
                        raise ValueError('The selected job was unavailable')
                    attempts += 1
                    successes += int(e['accepted'])
                    censored += int(e['censored'])
                elif e['bytes'] or e['accepted'] or e['censored']:
                    raise ValueError('Skipped decision has a result or debit')
                slots_wall.append(e['choose_wall_ns'])
                slots_cpu.append(e['choose_cpu_ns'])
            if (spent != ledger['spent'] or attempts != row['attempts'] or successes != row['accepted']
                    or censored != row['censored'] or not np.isclose(sum(slots_cpu)/1e6, row['choose_cpu_ms'])
                    or not np.isclose(np.percentile(slots_wall, 95)/1e6, row['choose_p95_ms'])
                    or row['planner_cpu_ms'] < row['choose_cpu_ms']):
                raise ValueError('Round telemetry differs from audited summary')
            all_rows.append(row)
    if len(all_rows) != protocol['sample_size']['total_tcp_episodes']:
        raise ValueError('Audit must include the complete registered panel')
    return all_rows


def cells(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['budget'], row['mode']].append(row)
    return list(groups.values())


def stratified(values, strata, rng, draws):
    point = np.mean(values, axis=0)
    accum = np.zeros((draws, values.shape[1]))
    for key in dict.fromkeys(strata):
        cell = values[[s == key for s in strata]]
        idx = rng.integers(len(cell), size=(draws, len(cell)))
        accum += cell[idx].sum(axis=1)
    return point, accum/len(values)


def intervals(point, bootstrap, alpha=.025):
    lo, hi = np.quantile(bootstrap, (alpha, 1-alpha), axis=0)
    return {m: [float(mid), float(a), float(b)]
            for m, mid, a, b in zip(METRICS, point, lo, hi, strict=True)}


def summarize(rows, rng, draws):
    point, sampled = stratified(np.asarray([metric(r) for r in rows]),
                                [(r['budget'], r['mode']) for r in rows], rng, draws)
    modes = Counter()
    for row in rows:
        modes.update(row.get('numerical_modes', {}))
    return dict(n=len(rows), done=sum(r['done'] for r in rows), requests=sum(r['requests'] for r in rows),
                estimates=intervals(point, sampled), median_p95_ms=median(r['choose_p95_ms'] for r in rows),
                median_cpu_ms=median(r['planner_cpu_ms'] for r in rows),
                total_bytes=sum(r['bytes'] for r in rows), total_attempts=sum(r['attempts'] for r in rows),
                base_attempts=sum(r.get('base_attempts', 0) for r in rows),
                blocked_extras=sum(r.get('blocked_extras', 0) for r in rows), numerical_modes=dict(modes))


def paired(left, right, rng, draws, alpha=.025):
    l, r = {x['seed']: x for x in left}, {x['seed']: x for x in right}
    if not l or l.keys() != r.keys():
        raise ValueError('Seed pairing failed')
    keys = sorted(l)
    strata = [(l[k]['budget'], l[k]['mode']) for k in keys]
    if strata != [(r[k]['budget'], r[k]['mode']) for k in keys]:
        raise ValueError('Paired conditions differ')
    delta = np.asarray([metric(l[k]) for k in keys])-np.asarray([metric(r[k]) for k in keys])
    point, sampled = stratified(delta, strata, rng, draws)
    return dict(n=len(keys), ci95=intervals(point, sampled), bounds=intervals(point, sampled, alpha),
                p=sign_test(delta[:, 0], rng))


def gates(protocol, tests):
    spec = protocol['selection']
    order = spec['simpler_first']
    results = {}
    for left, right in combinations(order, 2):
        key = f'{left}-{right}'
        natural, scarce = tests[key]['natural'], tests[key]['scarce']
        results[key] = dict(
            coverage=natural['bounds']['coverage'][1] > -spec['coverage_margin'],
            loss=natural['bounds']['loss'][2] < spec['loss_margin'],
            traffic=natural['bounds']['mb'][2] < spec['traffic_margin_MB'],
            scarce=scarce['bounds']['coverage'][1] > -spec['scarce_coverage_guard'])
    return results


def choose(protocol, panel, tests):
    order = protocol['selection']['simpler_first']
    point = {m: panel['natural'][m]['estimates'] for m in order}
    lead = min(order, key=lambda m: (-point[m]['coverage'][0], point[m]['loss'][0], point[m]['mb'][0], order.index(m)))
    gate = gates(protocol, tests)
    passes = {m: gate[f'{m}-{lead}'] for m in order[:order.index(lead)]}
    winner = next((m for m in order if m in passes and all(passes[m].values())), lead)
    return dict(point_leader=lead, selected=winner, noninferiority_vs_leader=passes, all_directed=gate)


def analyze(rows, protocol):
    spec = protocol['selection']
    rng = np.random.default_rng(spec['bootstrap_seed'])
    draws = spec['bootstrap_draws']
    alpha = protocol['sample_size']['type_i_per_ordered_pair']
    methods = tuple(protocol['candidates'])
    controls = tuple(protocol['controls'])
    natural = [r for r in rows if r['mode'] in spec['natural_modes']]
    scarce = [r for r in natural if r['budget'] in spec['scarce_budgets']]
    stress = [r for r in rows if r['mode'] == 'correlated']
    domains = {'natural': natural, 'scarce': scarce, 'stress': stress}
    panel = {}
    tests = {}
    external = {}
    groups = []
    for name, group in domains.items():
        comp = [r for r in group if r['controls']]
        panel[name] = {m: summarize([r for r in group if r['policy'] == m], rng, draws) for m in methods}
        panel[name+'_external'] = {m: summarize([r for r in comp if r['policy'] == m], rng, draws)
                                   for m in (*methods, *controls)}
        for left, right in combinations(methods, 2):
            tests.setdefault(f'{left}-{right}', {})[name] = paired(
                [r for r in group if r['policy'] == left], [r for r in group if r['policy'] == right],
                rng, draws, alpha)
        for left in methods:
            for right in controls:
                external.setdefault(f'{left}-{right}', {})[name] = paired(
                    [r for r in comp if r['policy'] == left], [r for r in comp if r['policy'] == right],
                    rng, draws)
    adjusted = holm({key: r['natural']['p'] for key, r in external.items()})
    for key, value in adjusted.items():
        external[key]['natural']['p_holm'] = value
    for cell in cells(rows):
        budget, mode = cell[0]['budget'], cell[0]['mode']
        for suite, subset, arms in (
                ('architecture', cell, methods), ('external', [r for r in cell if r['controls']], (*methods, *controls))):
            for m in arms:
                values = [r for r in subset if r['policy'] == m]
                groups.append(dict(suite=suite, policy=m, budget=budget, mode=mode,
                                   **summarize(values, rng, draws)))
    return dict(panel=panel, architecture_tests=tests, external_tests=external, by_cell=groups,
                decision=choose(protocol, panel, tests))


def sensitivity(rows, protocol):
    patch = dict(protocol['selection'], bootstrap_draws=6000)
    rng = np.random.default_rng(patch['bootstrap_seed']+1)
    by_policy = defaultdict(list)
    result = []
    for r in rows:
        by_policy[r['policy']].append(r)
    for arm, observed in sorted(by_policy.items()):
        method, mode, *_ = arm.split('/')
        reference = by_policy[method+'/base']
        if mode == 'base':
            continue
        for group, pred in (
            ('scarce', lambda r: r['budget'] in patch['scarce_budgets'] and r['mode'] in patch['natural_modes']),
            ('natural', lambda r: r['mode'] in patch['natural_modes']),
            ('stress', lambda r: r['mode'] == 'correlated'),
        ):
            left, right = ([r for r in panel if pred(r)] for panel in (observed, reference))
            # CPU instrumentation is TCP-only; retain replay decision-wall latency.
            left, right = ([dict(r, planner_cpu_ms=0.) for r in panel] for panel in (left, right))
            effect = paired(left, right, rng, patch['bootstrap_draws'])
            result.append(dict(arm=arm, group=group, n=effect['n'], delta=effect['ci95']))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    protocol = plan()
    rows = audit(args.state, protocol, read(args.state/'freeze.json'))
    results = analyze(rows, protocol)
    diagnostics = read(args.state/'sensitivity.json')['rows']
    results['sensitivity'] = sensitivity(diagnostics, protocol)
    args.out.mkdir(parents=True, exist_ok=True)
    dump(args.out/'analysis.json', results)
    gz_csv(args.out/'tcp.csv.gz', rows)
    gz_csv(args.out/'sensitivity.csv.gz', diagnostics)
    print('Audit complete', len(rows), results['decision'], flush=True)


if __name__ == '__main__':
    main()
