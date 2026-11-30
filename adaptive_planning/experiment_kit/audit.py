"""Technical audit and raw exports only. No scientific rankings or filtering."""
from hashlib import sha256
import csv
import json
from pathlib import Path
import sqlite3
import zipfile

from .methods import ACTIONS, make_method
from .plans import verify, parameters, save, canonical
from .runner import exclusive
from .environment import round_environment
from ..ocp_chain import verify_certificate
from ..ocp_randomness import BeaconSpec, LocalTestBeacon


REQUIRED = {
    'schema', 'selected', 'certificate', 'certificate_verified', 'action', 'decision',
    'controller', 'accepted', 'app_bytes', 'remaining_bytes', 'budget_censored',
    'repair_calls', 'full_wall_s', 'cpu_s', 'coordinator_memory', 'child_peak_rss_sum_bytes',
    'validation_accuracy', 'validation_loss', 'test_accuracy', 'test_loss',
    'before_sha256', 'after_sha256', 'model_hash', 'metrics', 'verifier', 'hidden_world',
}
DECISION_REQUIRED = {
    'available_actions', 'context_features', 'observed_mean', 'ucb_bonus',
    'byte_price', 'service_credit', 'virtual_queues', 'planned_credit_reserve',
    'targeted_feasibility_probe', 'skip_reason',
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ledger_audit(path):
    with sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro', uri=True) as db:
        db.execute('BEGIN')
        budget = db.execute('SELECT limit_bytes FROM config').fetchone()[0]
        spent, reserved, frames = db.execute('SELECT COALESCE(SUM(sent),0),COALESCE(SUM(CASE WHEN sent IS NULL THEN size ELSE 0 END),0),COUNT(*) FROM frames').fetchone()
        invalid = db.execute('SELECT COUNT(*) FROM frames WHERE size<0 OR sent<0 OR sent>size').fetchone()[0]
        totals = db.execute('SELECT spent,reserved,frames FROM totals WHERE id=1').fetchone()
    require(not invalid and 0 <= spent+reserved <= budget and totals == (spent, reserved, frames), 'Frame Ledger invariant failed')
    return dict(limit=budget, spent=spent, reserved=reserved, frames=frames)


def audit(directory, *, allow_partial=False):
    directory = Path(directory)
    plan = verify(directory)
    result = []
    paired = {}
    with exclusive(directory/'.run.lock'):
        for job in plan['jobs']:
            target = directory/'runs'/job['id']
            if not (target/'rounds.jsonl').exists():
                require(allow_partial, 'Missing episode '+job['id'])
                result.append(dict(job=job['id'], rounds=0, complete=False))
                continue
            raw = (target/'rounds.jsonl').read_bytes()
            rows = [json.loads(line) for line in raw.splitlines()]
            require(allow_partial or len(rows) == plan['horizon'], 'Incomplete horizon '+job['id'])
            require(len(rows) <= plan['horizon'], 'Extra rounds')
            engine = make_method(job['method'], 4, 2, ACTIONS, plan['horizon'], plan['byte_budget'],
                                 rng_seed=job['paired_seed'], **parameters(plan, job['method']))
            segments = {int(p.stem.rsplit('_', 1)[1]): json.loads(p.read_text())
                        for p in target.glob('chain_segment_*.json')}
            spent = 0
            previous = None
            for t, row in enumerate(rows, 1):
                require(REQUIRED <= set(row) and DECISION_REQUIRED <= set(row['decision']), 'Missing round telemetry')
                require(row['round'] == t and row['method'] == job['method'], 'Round/method mismatch')
                require(row['certificate_verified'] is True and row['invitation_counted'] is True, 'Unverified or uncounted invitation')
                chain = segments[row['chain_segment']]
                spec = BeaconSpec(**chain['beacon_spec'])
                require(spec == LocalTestBeacon().spec, 'Unexpected beacon authority')
                ticket = row['certificate']
                require(ticket['chain_id'] == chain['chain_id'] and ticket['contract'] == chain['contract'], 'Foreign chain ticket')
                require(list(verify_certificate(ticket, spec)) == row['selected'], 'Certificate roster mismatch')
                receipts = {r['block_number']: r for r in chain['receipts']}
                require(receipts[ticket['block_number']]['block_hash'] == ticket['block_hash'], 'Certificate receipt mismatch')
                anchors = {r['round']: r['modelHash'] for r in chain['model_events']}
                require(anchors[t] == row['model_hash'], 'Model anchor mismatch')
                context, world = round_environment(plan['network'], job['paired_seed'], t)
                require(row['context'] == context and row['hidden_world'] == world, 'Exogenous trace differs')
                token, action = engine.choose(row['selected'], row['decision']['remaining_bytes'],
                                              context=context, elapsed=row['elapsed_before'])
                require(action == row['action'] and engine.last_decision == row['decision'], 'Causal decision replay differs')
                cost = row['app_bytes']
                require(type(cost) is int and cost >= 0 and cost == row['metrics']['app_tx_bytes'], 'Byte meter mismatch')
                spent += cost
                require(spent == row['ledger']['spent'] <= plan['byte_budget'] and row['ledger']['reserved'] == 0, 'Hard budget exceeded or unsettled')
                require(row['remaining_bytes'] == plan['byte_budget']-spent, 'Remaining budget differs')
                if action is None:
                    require(cost == 0 and row['accepted'] == 0 and row['decision']['skip_reason'], 'Invalid defer accounting')
                if not row['accepted']:
                    require(row['before_sha256'] == row['after_sha256'], 'Rejected round changed model')
                if previous:
                    require(previous == row['before_sha256'], 'Model chain interrupted')
                previous = row['after_sha256']
                engine.feedback(token, row['accepted'], cost, row['full_wall_s'], censored=row['budget_censored'])
                require(engine.state() == row['controller'], 'Accounting/controller state replay differs')
                key = (job['block'], job['seed'], t)
                witness = (row['selected'], ticket['mixed'], row['initial_model_sha256'], world)
                if key in paired:
                    require(paired[key] == witness, 'Paired model/roster/exogenous conditions differ')
                paired[key] = witness
            ledger = ledger_audit(target/'budget.sqlite')
            require(ledger['spent'] == spent and ledger['reserved'] == 0 and ledger['limit'] == plan['byte_budget'], 'SQLite totals differ from journal')
            checkpoint = json.loads((target/'checkpoint.json').read_text())
            require(checkpoint['round'] == len(rows) and checkpoint['rows_sha256'] == sha256(raw).hexdigest(), 'Checkpoint journal mismatch')
            require(checkpoint['model_sha256'] == sha256((target/'model.bin').read_bytes()).hexdigest() == previous, 'Model checkpoint mismatch')
            complete = (target/'summary.json').exists() and len(rows) == plan['horizon']
            require(allow_partial or complete, 'Missing summary')
            if complete:
                summary = json.loads((target/'summary.json').read_text())
                require(summary['invited'] == engine.N.tolist() and summary['served'] == engine.served.tolist(), 'Final service denominator mismatch')
                require(summary['app_bytes'] == spent and summary['model_sha256'] == previous, 'Summary accounting differs')
            result.append(dict(job=job['id'], rounds=len(rows), complete=complete,
                               ledger=ledger, causal_replay=True, certificate_verified=True))
    report = dict(schema='ocp-fl-technical-audit/1', complete=all(j['complete'] for j in result),
                  checked=result, scope='Technical invariants and raw accounting only; no effectiveness analysis')
    save(directory/'technical_audit.json', report)
    return report


def raw_export(directory, destination):
    directory, destination = Path(directory), Path(destination)
    if destination.resolve().is_relative_to(directory.resolve()):
        raise ValueError('Export destination must be outside the source experiment directory')
    if destination.exists():
        raise ValueError('Export destination already exists; use a new path')
    verify(directory)
    with exclusive(directory/'.run.lock'):
        rows = []
        for path in sorted((directory/'runs').glob('*/rounds.jsonl')):
            rows.extend(dict(job=path.parent.name, **json.loads(s)) for s in path.read_text().splitlines())
        destination.mkdir(parents=True)
        save(destination/'rounds.json', rows)
        (destination/'rounds.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False, allow_nan=False)+'\n' for r in rows))
        fields = sorted(set().union(*(set(r) for r in rows))) if rows else ['job']
        with (destination/'rounds.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: json.dumps(v, ensure_ascii=False, allow_nan=False) if isinstance(v, (dict, list)) else v for k, v in row.items()})
        # Preserve every raw file, including rejected rounds and interrupted/error metadata.
        manifest = {}
        with zipfile.ZipFile(destination/'raw_archive.zip', 'x', compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(directory.rglob('*')):
                if path.is_symlink():
                    raise ValueError('Symlink in raw experiment tree; refuse to follow it')
                if path.is_file() and path.name not in ('.run.lock', 'STOP'):
                    if path.suffix.lower() in ('.key','.pem') or 'private_tls' in path.parts:
                        raise ValueError('Private key material must remain outside the raw result tree')
                    rel = path.relative_to(directory).as_posix()
                    manifest[rel] = sha256(path.read_bytes()).hexdigest()
                    archive.write(path, rel)
            archive.writestr('ARCHIVE_SHA256.json', canonical(manifest))
        save(destination/'export_manifest.json', dict(rows=len(rows), raw_files=manifest,
             csv_nested_fields='JSON strings; round rows are never filtered',
             archive_sha256=sha256((destination/'raw_archive.zip').read_bytes()).hexdigest()))
    return dict(rows=len(rows), files=['rounds.json', 'rounds.jsonl', 'rounds.csv', 'raw_archive.zip', 'export_manifest.json'])
