"""Audit final experiment evidence and compute paired inference on trace units."""

import argparse
from collections import defaultdict
from itertools import product
import csv
import gzip
import io
import json
from pathlib import Path
from statistics import mean

import numpy as np

from adaptive_planning.experiment_kit.audit import ledger_audit
from adaptive_planning.final_edge.policies import FAMILIES
from adaptive_planning.final_edge.scenario import BUDGETS, HORIZON, MODES
from experiments.final_edge.fedqueue import METHOD as FEDQUEUE
from experiments.final_edge.lean import METHOD as LEAN
from experiments.final_edge.run import select


def grouped(rows, key):
    result = defaultdict(list)
    for row in rows:
        result[key(row)].append(row)
    return dict(result)


def read(path):
    return json.loads(path.read_text())


def cohort(rows):
    return {r['seed'] for r in rows}


def summary(rows):
    def total(key):
        return sum(r[key] for r in rows)

    attempted = total('attempts')
    return dict(n=len(rows), done=total('done'), requested=total('requests'),
                coverage=mean(r['done']/r['requests'] for r in rows)*100,
                loss=mean(r['test_loss'] for r in rows), bytes=mean(r['bytes'] for r in rows),
                decision_p95_median=float(np.median([r['choose_p95_ms'] for r in rows])),
                attempts=attempted, rejected=total('network_rejections'), censored=total('censored'),
                failed_bytes=total('failed_bytes'))


def pairwise(rows, a, b, rng):
    strata = []
    pool = grouped([r for r in rows if r['policy'] in (a, b)],
                   lambda r: (r['budget'], r['mode'], r['workers']))
    for block in pool.values():
        left = {r['seed']: r for r in block if r['policy'] == a}
        right = {r['seed']: r for r in block if r['policy'] == b}
        if left.keys() != right.keys() or not left:
            raise ValueError(f'Unmatched pair {a}, {b}')
        delta = []
        for seed, x in sorted(left.items()):
            y = right[seed]
            if x['requests'] != y['requests']:
                raise ValueError('Workloads disagree within a pair')
            delta.append((100*(x['done']-y['done'])/x['requests'], x['test_loss']-y['test_loss'],
                          (x['bytes']-y['bytes'])/1e6))
        strata.append(np.asarray(delta))
    combined = np.concatenate(strata)
    resamples = sum(panel[rng.integers(len(panel), size=(10000, len(panel)))].sum(axis=1)
                    for panel in strata)/len(combined)
    out = {}
    for i, key in enumerate(('pp', 'loss', 'mb')):
        x = combined[:, i]
        out[key] = dict(diff=float(np.mean(x)), ci=np.quantile(resamples[:, i], [.025, .975]).tolist())
        if len(x) <= 16:
            flip = np.array(list(product((-1, 1), repeat=len(x))), dtype=np.int8)
            out[key]['p_sign'] = float(np.mean(abs(flip @ x) >= abs(sum(x))-1e-10))
    return out


def holm(comparisons):
    order = sorted((m for m in comparisons if 'p_sign' in comparisons[m]['pp']),
                   key=lambda m: comparisons[m]['pp']['p_sign'])
    floor = 0.
    for i, key in enumerate(order):
        row = comparisons[key]['pp']
        floor = max(floor, min(1., (len(order)-i)*row['p_sign']))
        row['holm'] = floor


def by_policy(rows, candidate, rng):
    policies = grouped(rows, lambda r: r['policy'])
    return dict(summary={f: summary(rs) for f, rs in policies.items()},
                differences={f: pairwise(rows, candidate, f, rng) for f in policies if f != candidate})


def calibration(rows):
    output = {}
    for key, block in {'all': rows, **grouped(rows, lambda r: r['mode']),
                        **grouped(rows, lambda r: str(r['width']))}.items():
        predictions = []
        for r in block:
            base = [x for x in rows if x['seed'] != r['seed'] and x['width'] == r['width']]
            near = [x for x in base if x['context'] == r['context']]
            exposed = [x for x in near if x['exposure'] == r['exposure']]
            prior = (sum(x['accepted'] for x in base)+1)/(len(base)+2)
            common = (sum(x['accepted'] for x in near)+5*prior)/(len(near)+5)
            p = (sum(x['accepted'] for x in exposed)+5*common)/(len(exposed)+5)
            predictions.append(p)
        actual = np.asarray([r['accepted'] for r in block])
        idealized = np.asarray([r['analytic_accepted'] for r in block])
        failed = [r for r in block if not r['accepted']]
        output[key] = dict(n=len(block), acceptance_actual=float(np.mean(actual)),
                           acceptance_analytic=float(np.mean(idealized)),
                           missed_accepts=int(np.sum(actual & ~idealized)),
                           false_accepts=int(np.sum(idealized & ~actual)),
                           analytic_brier=float(np.mean((actual-idealized.astype(float))**2)),
                           calibrated_brier=float(np.mean((actual-np.array(predictions))**2)),
                           real_bytes=mean(r['bytes'] for r in block), analytic_bytes=mean(r['analytic_bytes'] for r in block),
                           failure_bill=mean(r['bytes'] for r in failed) if failed else None)
    return output


def diagnosis(physical, replays, selected):
    actual = {(r['seed'], r['policy']): r for r in physical}
    out = {}
    for flag, cells in grouped(replays, lambda r: r.get('analytic', False)).items():
        predicted = {(r['seed'], r['policy']): r for r in cells}
        errors, costs, pairs = [], [], []
        for token, r in predicted.items():
            ref = actual[token]
            errors.append(abs(r['done']/r['requests']-ref['done']/ref['requests']))
            costs.append(abs(r['bytes']-ref['bytes']))
            seed, policy = token
            if policy != selected and (seed, selected) in predicted:
                dx = predicted[seed, selected]['done']-r['done']
                dy = actual[seed, selected]['done']-ref['done']
                pairs.append((dx, dy))
        out['analytic' if flag else 'calibrated'] = dict(
            episodes=len(errors), absolute_coverage_error_pp=100*mean(errors),
            absolute_traffic_error_mb=mean(costs)/1e6, pair_count=len(pairs),
            sign_agreement=mean(int(np.sign(a)==np.sign(b)) for a,b in pairs),
            opposite=sum(a*b < 0 for a,b in pairs))
    return out


def scale(rows):
    summary_rows = []
    for (n, method), cells in sorted(grouped(rows, lambda r: (r['active'], r['method'])).items()):
        ok = [r for r in cells if r['complete']]
        summary_rows.append(dict(active=n, policy=method, n=len(cells), done=len(ok),
                                 med_ms=float(np.median([r['ms'] for r in cells])),
                                 med_cpu_ms=(float(np.median([r['cpu_ms'] for r in cells]))
                                             if 'cpu_ms' in cells[0] else None),
                                 p95_ms=float(np.quantile([r['ms'] for r in cells], .95)),
                                 med_KiB=float(np.median([r['peak']/1024 for r in cells])),
                                 memory_done=sum(r['memory_complete'] for r in cells)))
    return summary_rows


def validation_selection(tuning, selection, supplementary):
    oracle = select([dict(r, test_loss=r['val_loss']) for r in tuning if r['policy'] in FAMILIES])
    controls = {}
    for method, original in supplementary.items():
        phases = {i: [r for r in tuning if (r['policy'], r['variant']) == (method, i)] for i in (0, 1)}
        fractions = {i: mean(r['done']/r['requests'] for r in rows) for i, rows in phases.items()}
        indices = [i for i in phases if fractions[i] >= max(fractions.values())-.01]
        controls[method] = min(indices, key=lambda i: (mean(r['val_loss'] for r in phases[i]),
                                                       mean(r['bytes'] for r in phases[i]),i)) == original['variant']
    return dict(same_method=oracle['selected']==selection['selected'], same_settings=oracle['picked']==selection['picked'],
                settings=oracle['picked'], supplementary=controls)


def store_table(path, rows):
    fields = sorted(set.union(*(set(r) for r in rows)))
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows({k: json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else v
                      for k,v in r.items()} for r in rows)
    path.write_bytes(gzip.compress(stream.getvalue().encode(), mtime=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    state, out = args.state, args.output
    out.mkdir(parents=True, exist_ok=True)
    selection = read(state/'selection.json')
    candidate = selection['selected']
    probes = read(state/'probes.json')['rows']
    tuning = (read(state/'tuning.json')['rows']+read(state/'fedqueue_tuning.json')['rows']+
              read(state/'lean_tuning.json')['rows'])
    virtual = (read(state/'virtual_validation.json')['rows']+read(state/'fedqueue_virtual_validation.json')['rows']+
               read(state/'lean_virtual_validation.json')['rows'])
    physical = [read(f) for f in sorted((state/'tcp').glob('*/summary.json'))]
    replays = read(state/'diagnosis.json')['rows']
    abl = read(state/'ablation.json')['rows']
    shared = read(state/'scale.json')['rows']+read(state/'scale-fedqueue.json')['rows']+read(state/'scale-lean.json')['rows']
    scales = read(state/'scale-isolated.json')['rows']
    cohorts = [cohort(p) for p in (probes, tuning, virtual, physical, abl)]
    if len(set.union(*cohorts)) != sum(map(len, cohorts)):
        raise ValueError('Overlapping calibration, tuning, validation or ablation seeds')
    n = len(FAMILIES)+2
    totals = (len(probes),len(tuning),len(virtual),len(physical),len(abl),len(scales))
    if totals != (4*HORIZON,12*2*n,72*n,12*n,24*7,4*n*6) or cohort(replays) != cohort(physical):
        raise ValueError(f'Incomplete benchmark {totals}')
    if any(not 0 <= r['bytes'] <= r['budget'] for r in [*tuning, *virtual, *physical, *abl]):
        raise ValueError('Ceiling exceeded')
    raw_tcp = []
    signed_contexts = {}
    for r in physical:
        path = state/'tcp'/f"{r['seed']}_{r['policy']}"/'rounds.jsonl'
        log = [json.loads(line) for line in path.read_text().splitlines()]
        measured = ledger_audit(path.parent/'budget.sqlite')
        if len(log) != HORIZON or sum(l['bytes'] for l in log) != r['bytes'] or (
            measured != r['ledger'] or measured['limit'] != r['budget'] or
            measured['spent'] != r['bytes'] or measured['reserved']):
            raise ValueError(f'Ledger inconsistency in {path}')
        matched = r['deck_sha256'], tuple((x['context'], tuple(x['roster'])) for x in log)
        if signed_contexts.setdefault(r['seed'], matched) != matched:
            raise ValueError(f'Unmatched signed input in {path}')
        charged = 0
        for t, e in enumerate(log, 1):
            charged += e['bytes']
            if e['slot'] != t or not 0 <= charged <= e['prefix_cap'] <= r['budget']:
                raise ValueError(f'Prefix violation in {path} at slot {t}')
            raw_tcp.append(dict(seed=r['seed'], policy=r['policy'], **{k:e.get(k) for k in (
                'slot','context','roster','choice','prefix_cap','accepted','censored','bytes','elapsed_s','price','exposure',
                'analytic','digest','errors')}))
    rng = np.random.default_rng(10580)
    tcp_main = by_policy(physical, candidate, rng)
    holm(tcp_main['differences'])
    protocol = read(Path(__file__).with_name('lean_protocol.json'))
    noninferiority = {m: pairwise(physical,m,candidate,rng) for m in (LEAN,'pooled_point') if m != candidate}
    recommended = candidate
    for m, r in noninferiority.items():
        if (r['pp']['ci'][0] > protocol['coverage_margin_pp'] and r['loss']['ci'][1] < protocol['loss_margin'] and
                r['mb']['ci'][1] < protocol['traffic_margin_mb']):
            recommended = m
            break
    supplementary = {FEDQUEUE:read(state/'fedqueue_selection.json'), LEAN:read(state/'lean_selection.json')}
    view = dict(selection=selection, diagnostics=calibration(probes), agreement=diagnosis(physical, replays, candidate),
                tcp=tcp_main,
                tcp_modes={mode: by_policy([r for r in physical if r['mode']==mode],candidate,rng) for mode in MODES},
                tcp_budgets={str(b): by_policy([r for r in physical if r['budget']==b],candidate,rng) for b in BUDGETS},
                tcp_cells={f'{r[0]}_{r[1]}': by_policy(rs,candidate,rng)
                           for r, rs in grouped(physical,lambda a:(a['budget'],a['mode'])).items()},
                virtual={str(w):by_policy([r for r in virtual if r['workers']==w],candidate,rng) for w in (4,8,12)},
                ablation=by_policy(abl,'switch',rng), scale=scale(scales), scale_shared=scale(shared),
                fedqueue_selection=supplementary[FEDQUEUE], lean_selection=supplementary[LEAN],
                selection_validation=validation_selection(tuning, selection, supplementary),
                simplification=dict(recommended=recommended, comparisons=noninferiority,
                                    recommendation_effect=by_policy(physical,recommended,rng) if recommended != candidate else None),
                episodes=dict(tcp=len(physical),virtual=len(virtual),attempts=len([r for r in raw_tcp if r['choice']])))
    if {r['policy'] for r in physical} != {*FAMILIES, FEDQUEUE, LEAN}:
        raise ValueError('Comparators differ from the frozen set')
    view['tcp_switch_modes'] = {k:sum(r['numerical_modes'][k] for r in physical if r['policy']=='switch')
                               for k in ('exact','short_mc','refined_mc')}
    serial = json.dumps(view, ensure_ascii=False, allow_nan=False, indent=2)+'\n'
    (out/'effects.json.gz').write_bytes(gzip.compress(serial.encode(), mtime=0))
    settings = dict(selection['picked'], **{m: r['variant'] for m,r in supplementary.items()})
    profile = dict(profile=recommended, variant=settings[recommended], tuned_candidate=candidate,
                   horizon=HORIZON, plan_sha256=selection['plan'], probe_sha256=selection['probe'])
    (out/'profile.json').write_text(json.dumps(profile, indent=2)+'\n', encoding='utf-8')
    for label, rows in (('probes',probes),('tuning',tuning),('tcp',physical),('tcp-slots',raw_tcp),('replay',virtual),
                        ('ablation',abl),('scale',scales),('scale-host-load',shared),('diagnosis',replays)):
        store_table(out/f'{label}.csv.gz',rows)


if __name__ == '__main__':
    main()
