"""Write paired bootstrap results, workload diagnostics and reproducible CSVs."""

import argparse
import csv
import gzip
from collections import defaultdict
import io
import json
from pathlib import Path
from statistics import mean

import numpy as np

from adaptive_planning.verified_tasks.decks import canonical_hash


def read(path):
    return json.loads(path.read_text())


def divided(rows, fn):
    by_key = defaultdict(list)
    for row in rows:
        by_key[fn(row)].append(row)
    return dict(by_key)


def row_summary(rows):
    attempted = sum(r['attempts'] for r in rows)
    d = dict(traces=len(rows), done=sum(r['done'] for r in rows), requests=sum(r['requests'] for r in rows),
             coverage=mean(r['done']/r['requests'] for r in rows), test_loss=mean(r['test_loss'] for r in rows),
             wire_MB=mean(r['bytes']/1e6 for r in rows), attempts=attempted,
             failed=sum(r['network_rejections'] for r in rows), censored=sum(r['censored'] for r in rows),
             loss_wire_MB=mean(r['failed_bytes']/1e6 for r in rows),
             choose_ms=mean(r['choose_p95_ms'] for r in rows))
    d['failure_rate'] = d['failed']/attempted if attempted else 0.
    return d


def compare(rows, candidate, baseline, sample_rng):
    relevant = [r for r in rows if r['policy'] in (candidate, baseline)]
    grouped = divided(relevant, lambda r: (r['budget'], r['workers'], r['shift']))
    if any(len(part) < 4 for part in grouped.values()):
        # Supplementary pairs have one trace per regime and cell. Resample
        # the two regimes together rather than producing a degenerate CI.
        grouped = divided(relevant, lambda r: (r['budget'], r['workers']))
    data = []
    for _, values in sorted(grouped.items()):
        left = {r['seed']: r for r in values if r['policy'] == candidate}
        right = {r['seed']: r for r in values if r['policy'] == baseline}
        if left.keys() != right.keys():
            raise ValueError(f'Unmatched pair {candidate} and {baseline}')
        delta = []
        for i, a in left.items():
            b = right[i]
            if a['requests'] != b['requests']:
                raise ValueError(f'Unmatched requests at {i}')
            delta.append([100*(a['done']-b['done'])/a['requests'], (a['bytes']-b['bytes'])/1e6,
                          a['test_loss']-b['test_loss']])
        data.append(np.array(delta))
    expected = np.concatenate(data).mean(axis=0)
    bootstrap = sum(part[sample_rng.integers(len(part), size=(6000, len(part)))].sum(axis=1)
                    for part in data)/sum(len(x) for x in data)
    return dict(zip(('coverage_pp', 'wire_MB', 'loss'),
                    (dict(diff=float(expected[i]), ci=np.quantile(bootstrap[:, i], [.025, .975]).tolist(),
                          ci_family=np.quantile(bootstrap[:, i], [.0025, .9975]).tolist()) for i in range(3)),
                    strict=True))


def scale_report(rows):
    output = []
    for key, block in divided(rows, lambda r: (r['active'], r['span'], r['mode'])).items():
        valid = [r for r in block if r['regret'] is not None]
        output.append(dict(active=key[0], span=key[1], mode=key[2], n=len(block),
                           finished=sum(r['action'] is not None for r in block),
                           comparable=len(valid), regret=mean(r['regret'] for r in valid) if valid else None,
                           agree=sum(r['regret'] <= 1e-10 for r in valid),
                           p50_ms=float(np.median([r['ms'] for r in block])),
                           p95_ms=float(np.quantile([r['ms'] for r in block], .95)),
                           median_KiB=float(np.median([r['peak']/1024 for r in block]))))
    return output


def csv_data(rows):
    stream = io.StringIO(newline='')
    keys = sorted(set().union(*(row.keys() for row in rows)))
    writer = csv.DictWriter(stream, fieldnames=keys, lineterminator='\n')
    writer.writeheader()
    writer.writerows({k: json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else v
                      for k, v in row.items()} for row in rows)
    return stream.getvalue().encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    state, output = args.state, args.output
    output.mkdir(parents=True, exist_ok=True)
    plan = read(Path(__file__).with_name('plan.json'))
    validation = read(state/'validation.json')
    rows, sig = validation['rows'], validation['signature']
    expected_count = (len(plan['validation']['budgets'])*len(plan['validation']['workers'])*
                      plan['validation']['traces_per_cell'])
    if len(rows) != len(sig['methods'])*expected_count or canonical_hash(plan) != sig['plan_sha256']:
        raise ValueError('Validation must be complete and match the original protocol')
    selected = read(state/'selection.json')
    candidate = selected['candidate']
    rng = np.random.default_rng(plan['bootstrap']['seed'])
    groups = {'all': rows}
    for key, cases in divided(rows, lambda r: r['budget']).items():
        groups[str(key)] = cases
    for key, cases in divided(rows, lambda r: (r['budget'], r['workers'])).items():
        groups[f'{key[0]}_{key[1]}'] = cases
    for key, cases in divided(rows, lambda r: r['workers']).items():
        groups[f'workers_{key}'] = cases
    for key, cases in divided(rows, lambda r: r['shift']).items():
        groups['shift' if key else 'bursty'] = cases
    effects = {}
    for key, cases in groups.items():
        by_policy = divided(cases, lambda r: r['policy'])
        effects[key] = dict(summary={m: row_summary(rs) for m, rs in by_policy.items()},
                            comparison={m: compare(cases, candidate, m, rng) for m in by_policy if m != candidate})
    tcp_rows = [read(f) for f in sorted((state/'tcp').glob('*/summary.json'))]
    raw = []
    for r in tcp_rows:
        path = state/'tcp'/f"{r['seed']}_{r['policy']}"/'rounds.jsonl'
        reports = [json.loads(line) for line in path.read_text().splitlines()]
        if (len(reports) != r['decisions'] or sum(q['bytes'] for q in reports) != r['bytes'] or
                r['ledger']['limit'] != r['budget'] or r['ledger']['spent'] != r['bytes'] or r['ledger']['reserved']):
            raise ValueError(f'Additional ledger reconciliation failed at {path}')
        for record in reports:
            raw.append(dict(seed=r['seed'], policy=r['policy'], **{k: record[k] for k in (
                'slot', 'context', 'roster', 'prefix_cap', 'choice', 'price', 'outage', 'accepted', 'bytes',
                'censored', 'elapsed_s')}, digest=record.get('digest')))
    scale = read(state/'scale.json')['rows']
    if len(scale) != 4*4*8*4:
        raise ValueError('Scalability study is incomplete')
    channel_rows = read(state/'channel.json')['rows']
    if len(channel_rows) != 18*4:
        raise ValueError('Channel study is incomplete')
    channel = divided(channel_rows, lambda r: r['policy'])
    channel_effects = dict(summary={m: row_summary(rs) for m, rs in channel.items()},
                           comparison={m: compare(channel_rows, 'full', m, rng) for m in channel if m != 'full'})
    channel_effects['cohort_without_delay'] = compare(channel_rows, 'no_delay', 'no_heterogeneity', rng)
    fixed_rows = read(state/'fixed_same_prefix.json')['rows']
    if len(fixed_rows) != 18:
        raise ValueError('Matched pacing comparison is incomplete')
    equal_pacing = channel_rows+fixed_rows
    by_fund = divided([r for r in equal_pacing if r['policy'] in ('full', 'fixed_same_prefix')],
                      lambda r: r['budget'])
    channel_effects['fixed_common_prefix'] = {str(b): compare(rs, 'full', 'fixed_same_prefix', rng)
                                             for b, rs in by_fund.items()}
    channel_effects['fixed_common_prefix']['all'] = compare(equal_pacing, 'full', 'fixed_same_prefix', rng)
    confirmation = read(state/'confirm.json')
    confirm_rows = confirmation['rows']
    if len(confirm_rows) != 36*len(confirmation['methods']):
        raise ValueError('Point-prediction confirmation is incomplete')
    point = divided(confirm_rows, lambda r: r['policy'])
    point_effects = dict(summary={m: row_summary(rs) for m, rs in point.items()},
                         comparison={m: compare(confirm_rows, 'no_bonus', m, rng) for m in point if m != 'no_bonus'},
                         margin_pp=confirmation['noninferiority_margin_pp'])
    pooled = read(state/'pooling.json')
    pooled_rows = pooled['rows']
    if len(pooled_rows) != 36*len(pooled['methods']):
        raise ValueError('Pooling confirmation is incomplete')
    tuning = read(state/'tuning.json')['rows']
    cohorts = [{r['seed'] for r in panel} for panel in (tuning, rows, tcp_rows, channel_rows, confirm_rows, pooled_rows)]
    if len(set.union(*cohorts)) != sum(map(len, cohorts)):
        raise ValueError('The experiment panels reused a trace seed')
    if any(not (0 <= r['bytes'] <= r['budget'] and 0 <= r['done'] <= r['requests'])
           for panel in (tuning, rows, channel_rows, fixed_rows, confirm_rows, pooled_rows) for r in panel):
        raise ValueError('A virtual evaluation violated the resource or outcome bound')
    by_pooling = divided(pooled_rows, lambda r: r['policy'])
    pool_effects = dict(summary={m: row_summary(rs) for m, rs in by_pooling.items()},
                        comparison={m: compare(pooled_rows, 'pooled_point', m, rng)
                                    for m in by_pooling if m != 'pooled_point'},
                        margin_pp=pooled['noninferiority_margin_pp'])
    report = dict(selection=selected, validation=effects, scale=scale_report(scale),
                  channel=channel_effects, confirmation=point_effects, pooling=pool_effects,
                  tcp=tcp_rows, signature=sig,
                  virtual_failure_rate=mean(r['base_potential_reject_fraction'] for r in rows
                                            if r['policy'] == candidate))
    serial = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)+'\n'
    (output/'effects.json.gz').write_bytes(gzip.compress(serial.encode(), mtime=0))
    for name, entries in [('validation', rows), ('scale', scale), ('tcp-slots', raw),
                          ('channel', equal_pacing), ('confirm', confirm_rows), ('pooling', pooled_rows),
                          ('tuning', tuning)]:
        if entries:
            (output/f'{name}.csv.gz').write_bytes(gzip.compress(csv_data(entries), mtime=0))


if __name__ == '__main__':
    main()
