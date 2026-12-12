"""Audit the complete held-out panel and estimate paired, stratified effects."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import io
import json
from pathlib import Path
from statistics import median

import numpy as np

from adaptive_planning.ba_experiment import dump
from adaptive_planning.edge_factorial.scenario import Network, requests
from adaptive_planning.experiment_kit.audit import ledger_audit
from adaptive_planning.final_edge.scenario import exposure
from adaptive_planning.verified_tasks.decks import canonical_hash
from experiments.edge_factorial.run import PLAN, blocks


METRICS = ('coverage', 'loss', 'mb')
NAMES = {
    'legacy16': 'Monte Carlo Windows (16)', 'exact_pd': 'Exact-PD',
    'pooled_point': 'pooled_point', 'switch': 'Switch-PD', 'lean': 'Lean',
    'memory': 'Lean + память', 'edf': 'EDF', 'cp_sat': 'CP-SAT',
    'resolving': 'Adaptive Re-Solving', 'fedcompass': 'FedCompass',
}


def gz_csv(path, rows):
    fields = list(dict.fromkeys(key for r in rows for key in r))
    with path.open('wb') as stream, gzip.GzipFile(filename='', fileobj=stream, mode='wb', mtime=0) as zipped:
        with io.TextIOWrapper(zipped, encoding='utf-8', newline='') as wrapper:
            writer = csv.DictWriter(wrapper, fields)
            writer.writeheader()
            writer.writerows(rows)


def audit(state, plan, frozen, probes):
    if (canonical_hash(plan), canonical_hash(probes)) != (frozen['plan_hash'], frozen['probe_hash']):
        raise ValueError('The frozen design does not match the observed probe panel')
    methods = frozen['chosen']
    signature = canonical_hash([plan, probes, sorted(methods.items()), frozen['memory']['strength']])
    rows, slots = [], []
    for case in blocks(plan, 'test'):
        seed, budget, mode = (case[k] for k in ('seed', 'budget', 'mode'))
        deck = json.loads((state/'decks'/f'{seed}.json').read_text())
        o_digest = deck['tickets_sha256']
        if canonical_hash(deck['tickets']) != o_digest or len(deck['tickets']) != plan['horizon']:
            raise ValueError(f'Corrupt deck {seed}')
        network = Network(seed, mode)
        common = None
        for method, variant in methods.items():
            path = state/'tcp'/f'{seed}_{method}'
            summary = json.loads((path/'summary.json').read_text())
            trace = [json.loads(line) for line in (path/'rounds.jsonl').read_text().splitlines()]
            identity = canonical_hash([signature, case, method, variant, o_digest])
            ledger = ledger_audit(path/'budget.sqlite')
            if (summary['identity'] != identity or o_digest != summary['deck_sha256']
                    or summary['ledger'] != ledger or ledger['limit'] != budget or ledger['reserved']
                    or ledger['spent'] != summary['bytes'] or len(trace) != plan['horizon']):
                raise ValueError(f'Ledger or identity audit failed for {path.name}')
            spent = 0
            shared = []
            for t, step in enumerate(trace, 1):
                c, _, truth = network.slot(t)
                roster = tuple(step['roster'])
                risk = exposure(truth, roster)
                if (step['slot'] != t or step['context'] != c or step['exposure'] != risk
                        or not spent+step['bytes'] <= step['prefix_cap'] <= budget
                        or not step['choice'] and step['bytes']):
                    raise ValueError(f'Invalid independent environment or charge at {path.name}:{t}')
                shared.append((c, roster, risk))
                spent += step['bytes']
                a = step['choice'] or {}
                analytical = step['analytic'] or {}
                slots.append(dict(seed=seed, mode=mode, budget=budget, policy=method, slot=t, context=c,
                                  exposure=risk, roster=''.join(map(str, roster)), prefix=step['prefix_cap'],
                                  paid_to_date=spent, attempted=bool(a), job=a.get('job'), width=a.get('width'),
                                  finish=a.get('partner') is not None,
                                  partner=''.join(map(str, a['partner'])) if a.get('partner') else None,
                                  accepted=step['accepted'],
                                  censored=step['censored'], bytes=step['bytes'], elapsed=step['elapsed_s'],
                                  analytic_accepted=analytical.get('accepted'), analytic_bytes=analytical.get('bill'),
                                  down_roles=' '.join(truth['down_roles']),
                                  errors=' | '.join(step.get('errors', []))))
            if (common is not None and shared != common) or spent != ledger['spent']:
                raise ValueError(f'Nonpaired trace or changed ledger for {path.name}')
            common = shared
            network_rejections = sum(bool(r['choice']) and not r['accepted'] and not r['censored'] for r in trace)
            budget_rejections = sum(bool(r['choice']) and not r['accepted'] and r['censored'] for r in trace)
            if network_rejections+budget_rejections != summary['rejected']:
                raise ValueError(f'Rejection totals disagree for {path.name}')
            rows.append(dict(summary, network_rejections=network_rejections, budget_rejections=budget_rejections))
    return rows, slots


def triple(row):
    return row['done']/row['requests'], row['test_loss'], row['bytes']/1e6


def vector_stats(point, distribution):
    lo, hi = np.quantile(distribution, (.025, .975), axis=0)
    return {name: [float(x), float(a), float(b)]
            for name, x, a, b in zip(METRICS, point, lo, hi, strict=True)}


def sign_test(difference, rng):
    observed = abs(difference.mean())
    n = len(difference)
    if n <= 16:
        signs = 2*((np.arange(2**n)[:, None] >> np.arange(n)) & 1)-1
        return float(np.mean(abs(signs @ difference/n) >= observed-1e-12))
    count, samples = 1, 20000
    for _ in range(10):
        signs = 2*rng.integers(0, 2, (samples//10, n))-1
        count += int(np.sum(abs(signs @ difference/n) >= observed-1e-12))
    return count/(samples+1)


def holm(pvalues):
    high = 0.
    adjusted = {}
    for i, (name, p) in enumerate(sorted(pvalues.items(), key=lambda row: row[1])):
        high = max(high, min(1., (len(pvalues)-i)*p))
        adjusted[name] = high
    return adjusted


def meets(cell, cover, loss):
    return (cover is None or cell[0]+1e-12 >= cover) and (loss is None or cell[1] <= loss+1e-12)


def resource_targets(mean, draws, plan):
    c_targets, l_targets = plan['coverage_targets'], plan['loss_targets']
    targets = [('coverage', c, None) for c in c_targets]+[('loss', None, l) for l in l_targets]+[
        ('joint', c, l) for c, l in zip(c_targets, l_targets, strict=True)]
    budgets = np.array(plan['budgets'])/1e6
    rows = []
    for mi, mode in enumerate(plan['modes']):
        for kind, cover, loss in targets:
            eligible = [i for i, point in enumerate(mean[:, mi]) if meets(point, cover, loss)]
            first = eligible[0] if eligible else None
            b = draws[:, mi]
            passes = np.ones(b.shape[:2], dtype=bool)
            if cover is not None:
                passes &= b[:, :, 0] >= cover-1e-12
            if loss is not None:
                passes &= b[:, :, 1] <= loss+1e-12
            any_pass = passes.any(axis=0)
            first_hit = passes.argmax(axis=0)[any_pass]
            hit = first_hit.size
            paid = b[first_hit, np.flatnonzero(any_pass), 2]
            rows.append(dict(mode=mode, criterion=kind, coverage=cover, loss=loss,
                             offered=float(budgets[first]) if eligible else None,
                             paid=float(mean[first, mi, 2]) if eligible else None,
                             least_paid=float(min(mean[i, mi, 2] for i in eligible)) if eligible else None,
                             offered_low=float(budgets[first_hit].min()) if hit else None,
                             offered_high=float(budgets[first_hit].max()) if hit else None,
                             paid_conditional_95=np.quantile(paid, (.025, .975)).tolist() if hit else None,
                             grid_probabilities=[float(np.mean(first_hit == i)*hit/len(any_pass)) if hit else 0.
                                                 for i in range(len(budgets))],
                             reach_fraction=float(hit/len(any_pass))))
    return rows


def effects(rows, plan, frozen):
    budgets, modes = plan['budgets'], plan['modes']
    counts = plan['test']['traces_per_cell']
    rng = np.random.default_rng(plan['inference']['seed'])
    n_boot = plan['inference']['samples']
    index = rng.integers(counts, size=(len(budgets), len(modes), n_boot, counts))
    cube, draws, means = {}, {}, {}
    cell_rows, summaries, deterioration, targets = [], {}, {}, []
    for method in frozen['chosen']:
        selected = [r for r in rows if r['policy'] == method]
        series = np.array([[[
            triple(r) for r in sorted(selected, key=lambda a: a['seed']) if (r['budget'], r['mode']) == (b, mode)
        ] for mode in modes] for b in budgets])
        if series.shape != (len(budgets), len(modes), counts, len(METRICS)):
            raise ValueError('Incomplete paired panel')
        mu = series.mean(axis=2)
        samples = series[np.arange(len(budgets))[:, None, None, None],
                         np.arange(len(modes))[None, :, None, None], index].mean(axis=-2)
        cube[method], draws[method], means[method] = series, samples, mu
        summaries[method] = dict(metrics=vector_stats(mu.mean(axis=(0, 1)), samples.mean(axis=(0, 1))),
                                 **{key: sum(r[key] for r in selected) for key in (
                                     'done', 'requests', 'attempts', 'network_rejections', 'censored', 'failed_bytes')},
                                 total_bytes=sum(r['bytes'] for r in selected),
                                 completed_loss=sum(r['requests']*r['test_loss']
                                                    -(r['requests']-r['done'])*np.log(10) for r in selected)
                                 /max(1, sum(r['done'] for r in selected)),
                                 median_p95_ms=median(r['choose_p95_ms'] for r in selected))
        if method == 'cp_sat':
            summaries[method].update(cp_calls=sum(r['cp_calls'] for r in selected if 'cp_calls' in r),
                                     cp_optimal=sum(r['cp_optimal'] for r in selected if 'cp_optimal' in r))
        for bi, budget in enumerate(budgets):
            for mi, mode in enumerate(modes):
                cell = [r for r in selected if (r['budget'], r['mode']) == (budget, mode)]
                cell_rows.append(dict(policy=method, mode=mode, budget=budget,
                                      metrics=vector_stats(mu[bi, mi], samples[bi, mi]),
                                      **{key: sum(r[key] for r in cell) for key in (
                                          'done', 'requests', 'attempts', 'network_rejections', 'censored','failed_bytes')}))
        critical = mu[0]-mu[-1]
        critical_boot = samples[0]-samples[-1]
        reliability = mu[:, -1]-mu[:, 0]
        reliability_boot = samples[:, -1]-samples[:, 0]
        deterioration[method] = dict(
            at_budget={str(b): vector_stats(reliability[i], reliability_boot[i]) for i, b in enumerate(budgets)},
            at_mode={m: vector_stats(critical[j], critical_boot[j]) for j, m in enumerate(modes)},
            interaction=vector_stats(critical[-1]-critical[0], critical_boot[-1]-critical_boot[0]),
            budget_slopes={f'{a}-{b}': {m: vector_stats((mu[i+1, j]-mu[i, j])*1e6/(b-a),
                                                       (samples[i+1, j]-samples[i, j])*1e6/(b-a))
                                       for j, m in enumerate(modes)}
                           for i, (a, b) in enumerate(zip(budgets[:-1], budgets[1:], strict=True))},
            reliability_steps={f'{a}-{b}': {
                str(budget): vector_stats(mu[i, j+1]-mu[i, j], samples[i, j+1]-samples[i, j])
                for i, budget in enumerate(budgets)}
                for j, (a, b) in enumerate(zip(modes[:-1], modes[1:], strict=True))})
        targets.extend(dict(policy=method, **row) for row in resource_targets(mu, samples, plan))
    pairs = {}
    for method in frozen['chosen']:
        pairs[method] = {}
        for competitor in frozen['chosen']:
            if method == competitor:
                continue
            delta, boot = means[method]-means[competitor], draws[method]-draws[competitor]
            pair = dict(overall=vector_stats(delta.mean(axis=(0, 1)), boot.mean(axis=(0, 1))),
                        by_mode={m: vector_stats(delta[:, i].mean(axis=0), boot[:, i].mean(axis=0))
                                 for i, m in enumerate(modes)},
                        by_budget={str(b): vector_stats(delta[i].mean(axis=0), boot[i].mean(axis=0))
                                   for i, b in enumerate(budgets)},
                        robustness=vector_stats((delta[:, -1]-delta[:, 0]).mean(axis=0),
                                                (boot[:, -1]-boot[:, 0]).mean(axis=0)),
                        by_cell={str(b): {m: vector_stats(delta[i, j], boot[i, j]) for j, m in enumerate(modes)}
                                 for i, b in enumerate(budgets)})
            pairs[method][competitor] = pair
    primary = frozen['primary']['policy']
    diff = {m: (cube[primary]-cube[m])[..., 0].ravel() for m in plan['controls']}
    p = {m: sign_test(series, rng) for m, series in diff.items()}
    for m, adjusted in holm(p).items():
        pairs[primary][m].update(p=p[m], p_holm=adjusted)
    references = ['switch']
    if primary not in ('lean', 'switch'):
        references.append(primary)
    spec = plan['simplification']
    def supported(reference):
        pair = pairs['lean'][reference]
        return (pair['overall']['coverage'][1]*100 > spec['coverage_margin_pp']
                and all(group['coverage'][1]*100 > spec['per_mode_margin_pp'] for group in pair['by_mode'].values())
                and pair['overall']['loss'][2] < spec['loss_margin']
                and pair['overall']['mb'][2] < spec['extra_traffic_mb'])
    checks = {ref: supported(ref) for ref in references}
    profile = 'lean' if all(checks.values()) else primary
    return dict(cells=cell_rows, panel=summaries, paired=pairs, deterioration=deterioration, targets=targets,
                primary=primary, profile=profile, simplification=checks)


def diagnose(plan, frozen, probes, slots, replay):
    rows = []
    for mode in plan['modes']:
        probe = [r for r in probes if r['mode'] == mode]
        mismatch = Counter((r['analytic_accepted'], r['accepted']) for r in probe if not r['censored'])
        common_failures = [r for r in probe if not r['censored'] and not (r['accepted'] or r['analytic_accepted'])]
        exogenous = [r for r in slots if r['mode'] == mode and r['policy'] == frozen['primary']['policy']]
        runs = []
        last_seed = None
        last_run = 0
        for r in exogenous:
            if r['seed'] != last_seed or not r['down_roles']:
                if last_run:
                    runs.append(last_run)
                last_run = 0
            last_run += bool(r['down_roles'])
            last_seed = r['seed']
        if last_run:
            runs.append(last_run)
        rows.append(dict(mode=mode, probes=len(probe), accepted=sum(r['accepted'] for r in probe),
                         analytic_accepted=sum(r['analytic_accepted'] for r in probe),
                         discordant=sum(mismatch[x] for x in ((False, True), (True, False))),
                         analytic_mb=sum(r['analytic_bytes'] for r in probe)/1e6,
                         paid_mb=sum(r['bytes'] for r in probe)/1e6,
                         common_failures=len(common_failures),
                         failure_tcp_median=median(r['bytes'] for r in common_failures) if common_failures else None,
                         failure_analytic_median=median(r['analytic_bytes'] for r in common_failures)
                         if common_failures else None,
                         failure_tcp_max=max((r['bytes'] for r in common_failures), default=None),
                         exposure=[sum(r['exposure'] == i for r in exogenous) for i in range(3)],
                         role_silence_runs=runs))
    temporal = {}
    if replay:
        for policy in frozen['chosen']:
            baseline = {r['seed']: np.array(triple(r)) for r in replay if r['policy'] == policy
                        and r['mode'] == 'correlated' and not r.get('shuffle', False)}
            grouped = [np.array(triple(r))-baseline[r['seed']] for r in replay if r['policy'] == policy
                       and r.get('shuffle', False)]
            if grouped:
                delta = np.stack(grouped)
                rng = np.random.default_rng(plan['inference']['seed'])
                series = delta.reshape(len(plan['budgets']), -1, 3)
                idx = rng.integers(series.shape[1], size=(series.shape[0], plan['inference']['samples'],
                                                          series.shape[1]))
                boot = series[np.arange(series.shape[0])[:, None, None], idx].mean(axis=(0, 2))
                temporal[policy] = vector_stats(delta.mean(axis=0), boot)
    receipts = defaultdict(list)
    for row in slots:
        receipts[row['seed'], row['policy']].append(row)
    blockers = defaultdict(Counter)
    for (seed, policy), episode in receipts.items():
        deadlines = {r.id: r.deadline for r in requests(seed)}
        taken = {(r['job'], r['width'], r['partner']) for r in episode if r['finish'] and r['accepted']}
        totals = blockers[episode[0]['mode'], policy]
        for r in episode:
            if not r['accepted'] or r['finish']:
                continue
            totals['open'] += 1
            if (r['job'], r['width'], r['roster']) in taken:
                continue
            totals['unmatched'] += 1
            totals['unmatched_mb_sum'] += r['bytes']/1e6
            complement = ''.join(str(i) for i in range(4) if str(i) not in r['roster'])
            opportunities = [p for p in episode[r['slot']:deadlines[r['job']]] if p['roster'] == complement]
            if not opportunities:
                totals['no_certificate'] += 1
            elif all(p['exposure'] == 2 for p in opportunities):
                totals['all_exposed_worker'] += 1
            elif not any(p['job'] == r['job'] and p['width'] == r['width'] for p in opportunities):
                totals['certificate_without_matching_attempt'] += 1
            else:
                totals['matching_attempt_without_completion'] += 1
    unresolved = [dict(mode=mode, policy=policy, **dict(counts))
                  for (mode, policy), counts in sorted(blockers.items())]
    return dict(probes=rows, shuffle=temporal, unresolved_receipts=unresolved)


def compare_replay(physical_cells, replay):
    observed = defaultdict(list)
    for r in replay:
        if not r.get('shuffle', False):
            observed[r['policy'], r['budget'], r['mode']].append(triple(r))
    comparison = []
    for cell in physical_cells:
        key = cell['policy'], cell['budget'], cell['mode']
        if key in observed:
            mu = np.mean(observed[key], axis=0)
            estimates = dict(zip(METRICS, mu.tolist(), strict=True))
            delta = {m: cell['metrics'][m][0]-estimates[m] for m in METRICS}
            comparison.append(dict(policy=key[0], budget=key[1], mode=key[2], replay=estimates, tcp_minus_replay=delta))
    return comparison


def read(path):
    compressed = path.with_suffix(path.suffix+'.gz')
    if not path.exists() and compressed.exists():
        with gzip.open(compressed, 'rt', encoding='utf-8') as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    state, out = args.state, args.out
    plan, frozen = read(PLAN), read(state/'selection.json')
    probes = read(state/'probes.json')['rows']
    rows, slots = audit(state, plan, frozen, probes)
    replay = read(state/'replay_test.json')['rows'] if (state/'replay_test.json').exists() else []
    report = effects(rows, plan, frozen)
    report['diagnostics'] = diagnose(plan, frozen, probes, slots, replay)
    report['diagnostics']['tcp_replay'] = compare_replay(report['cells'], replay)
    out.mkdir(parents=True, exist_ok=True)
    dump(out/'analysis.json', report)
    dump(out/'selection.json', frozen)
    dump(out/'profile.json', dict(policy=report['profile'], variant=frozen['chosen'][report['profile']],
                                  primary=report['primary'], simplification=report['simplification'],
                                  horizon=plan['horizon'], plan_hash=frozen['plan_hash'],
                                  probe_hash=frozen['probe_hash']))
    gz_csv(out/'targets.csv.gz', report['targets'])
    gz_csv(out/'tcp.csv.gz', rows)
    gz_csv(out/'tcp-slots.csv.gz', slots)
    gz_csv(out/'probes.csv.gz', probes)
    gz_csv(out/'tuning.csv.gz', read(state/'tuning.json')['rows'])
    if replay:
        gz_csv(out/'replay.csv.gz', replay)
    if (state/'scale.json').exists():
        gz_csv(out/'scale.csv.gz', read(state/'scale.json')['rows'])
    print(report['profile'], len(rows), len(slots), flush=True)


if __name__ == '__main__':
    main()
