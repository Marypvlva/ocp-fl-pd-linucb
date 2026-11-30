"""Real multi-process aggregation/verification; no inferred crypto timings."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import resource
import secrets
import sys
import time

from . import primitives as c
from .fixtures import load
from .transport import Endpoint
from .wire import source_hashes


PROTOCOLS = ('verifl2022', 'lightverifl_layer')
SCENARIOS = ('honest', 'tamper_aggregate', 'drop_before_upload', 'drop_after_upload', 'insufficient_quorum')


class ProtocolAbort(Exception):
    pass


def phase(peers, ids, operation, arguments=None, payload=b''):
    answers = {}; errors = []
    def call(i):
        args = arguments(i) if callable(arguments) else arguments
        data = payload(i) if callable(payload) else payload
        return peers[i].invoke(operation, args or {}, data)
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(call, i): i for i in ids}
        for future in as_completed(futures):
            i = futures[future]
            try:
                answers[i] = future.result()
            except Exception as exc:
                errors.append(dict(client=i, operation=operation, type=type(exc).__name__, error=str(exc)))
    if errors:
        raise ProtocolAbort(json.dumps(errors, sort_keys=True))
    return answers


def run_case(fixture, directory, *, protocol, scenario='honest', threshold=3,
             network=None, placement=None, queue_drained=False):
    if protocol not in PROTOCOLS or scenario not in SCENARIOS or type(threshold) is not int or not 3 <= threshold <= 4:
        raise ValueError('Unknown protocol/scenario or weakened four-party threshold')
    if placement and not queue_drained:
        raise ValueError('No SSH until --queue-drained is explicitly supplied')
    directory = Path(directory)
    if directory.exists():
        raise ValueError('Case directory already exists; preserve raw records and choose a new one')
    directory.mkdir(parents=True)
    vectors, fixture_meta = load(fixture)
    d = fixture_meta['dimension']
    network = network or dict(codec='zlib1', timeout_s=180., rate_MBps=[0.]*4, delay_ms=[0.]*4)
    settings = dict(schema='ocp-crypto-bench/1', protocol=protocol, scenario=scenario,
                    threshold=threshold, dimension=d, fixture=fixture_meta,
                    network=network, transport='ssh-stdio' if placement else 'local-tcp',
                    source_sha256=source_hashes(), placement=placement,
                    input_security='diagnostic public fixture; crypto private keys/seeds are NOT derived from its seed')
    (directory/'settings.json').write_text(json.dumps(settings, indent=2)+'\n')
    peers = {}; timings = {}; active = list(range(4)); verifiers = []
    client_results = {}; outcome = 'protocol_abort'; error = None
    drop_events = []; published_sha = None; aggregate_s = None; server_recovery_s = None
    setup_start = time.perf_counter(); round_start = None
    try:
        for i in range(4):
            peers[i] = Endpoint(i, directory, network, placement=placement, queue_drained=queue_drained)
        session = secrets.token_hex(16)
        init = phase(peers, range(4), 'initialize', lambda i: dict(id=i, dimension=d, threshold=threshold,
            protocol=protocol, session=session, fixture_sha256=fixture_meta['sha256'],
            network=dict(rate_MBps=network['rate_MBps'][i], delay_ms=network['delay_ms'][i])),
            lambda i: vectors[i].tobytes())
        identities = {str(i): result[0]['signing_key'] for i, result in init.items()}
        setup_s = time.perf_counter()-setup_start
        round_start = time.perf_counter()
        for name, op, args in [('advertise', 'advertise', dict(identities=identities))]:
            start = time.perf_counter(); advertised = phase(peers, range(4), op, args)
            timings[name+'_s'] = time.perf_counter()-start
        ads = [advertised[i][0] for i in range(4)]
        start = time.perf_counter()
        shared = phase(peers, range(4), 'share', dict(adverts=ads))
        timings['share_metadata_s'] = time.perf_counter()-start
        routed = {}
        for i in range(4):
            routed[i] = dict(metadata={str(j): dict(metadata=shared[j][0]['metadata'],
                **({'box': shared[j][0]['boxes'][str(i)]} if i != j else {})) for j in range(4)})
        if scenario in ('drop_before_upload', 'insufficient_quorum'):
            dropped = [3] if scenario == 'drop_before_upload' else [2, 3]
            for i in dropped:
                observation=peers[i].disconnect(); active.remove(i)
                drop_events.append(dict(client=i, stage='before_upload', real_process_disconnected=True,**observation))
        start = time.perf_counter()
        uploaded = phase(peers, active, 'upload', lambda i: routed[i])
        timings['upload_with_proofs_s'] = time.perf_counter()-start
        if len(active) < threshold:
            raise ProtocolAbort('Fewer than t input contributors; no aggregation accepted')
        start = time.perf_counter()
        aggregate = c.vector_sum((c.vector_unpack(uploaded[i][1], d) for i in active), d)
        aggregate_s = time.perf_counter()-start
        if scenario == 'tamper_aggregate':
            aggregate[0] = (aggregate[0]+1) % c.Q
        published = c.vector_pack(aggregate); published_sha = sha256(published).hexdigest()
        verifiers = list(active)
        if scenario == 'drop_after_upload':
            observation=peers[3].disconnect(); verifiers.remove(3)
            drop_events.append(dict(client=3, stage='after_upload', real_process_disconnected=True,**observation))
        if len(verifiers) < threshold:
            raise ProtocolAbort('Fewer than t surviving verifiers')
        start = time.perf_counter()
        synced = phase(peers, verifiers, 'publish', dict(tags=[uploaded[i][0] for i in active]), published)
        timings['publish_and_consistency_s'] = time.perf_counter()-start
        start = time.perf_counter()
        opened = phase(peers, verifiers, 'opening', dict(syncs=[synced[i][0] for i in verifiers]))
        timings['open_and_recover_s'] = time.perf_counter()-start
        start = time.perf_counter()
        if protocol == 'verifl2022':
            seeds = {}; keys = {}
            for j in active:
                if j in opened:
                    seeds[str(j)] = opened[j][0]['body']['own_seed']
                else:
                    values = c.combine_bytes([(i, opened[i][0]['body']['seed_shares'][str(j)])
                                               for i in sorted(opened)], threshold, [32, 32])
                    seeds[str(j)] = [v.hex() for v in values]
            for j in sorted(set(range(4))-set(active)):
                values = c.combine_bytes([(i, opened[i][0]['body']['key_shares'][str(j)])
                                           for i in sorted(opened)], threshold, [32, 32])
                keys[str(j)] = [v.hex() for v in values]
            final_args = dict(seeds=seeds, keys=keys)
        else:
            final_args = dict(openings=[opened[i][0] for i in sorted(opened)])
        server_recovery_s = time.perf_counter()-start
        start = time.perf_counter()
        finalized = phase(peers, verifiers, 'finalize', final_args)
        timings['unmask_and_verify_s'] = time.perf_counter()-start
        client_results = {str(i): finalized[i][0] for i in finalized}
        outcome = 'accepted' if all(r['accepted'] for r in client_results.values()) else 'rejected_tampering'
    except (Exception,KeyboardInterrupt) as exc:
        setup_s = time.perf_counter()-setup_start if round_start is None else setup_s
        error = dict(type=type(exc).__name__, message=str(exc))
        if isinstance(exc,KeyboardInterrupt):outcome='interrupted'
    finally:
        round_wall = time.perf_counter()-round_start if round_start is not None else None
        for peer in peers.values():
            peer.close()
    records = [dict(record, client=i) for i, peer in sorted(peers.items()) for record in peer.records]
    protocol_records = [r for r in records if r['operation'] not in ('initialize', 'close')]
    # Evaluator only. Neither this vector nor its digest was supplied to any
    # client/server proof step. A mismatch remains visible even if accepted.
    expected = c.vector_sum(([int(x) % c.Q for x in vectors[i]] for i in active), d)
    expected_sha = sha256(c.vector_pack(expected)).hexdigest()
    truth_match = bool(client_results) and all(r['output_sha256'] == expected_sha for r in client_results.values())
    accepted = outcome == 'accepted'
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform == 'darwin' else 1024)
    row = dict(schema='ocp-crypto-result/1', protocol=protocol, scenario=scenario, dimension=d, clients=4,
        threshold=threshold, fixture_sha256=fixture_meta['sha256'], input_rows_sha256=fixture_meta['rows_sha256'],
        outcome=outcome, protocol_accepted=accepted, evaluator_truth_match=truth_match,
        ocp_full_roster_accepted=accepted and truth_match and active == [0, 1, 2, 3],
        included_clients=active, verifier_clients=verifiers, drop_events=drop_events, error=error,
        setup_wall_s=setup_s, round_wall_s=round_wall, phase_wall_s=timings,
        aggregation_s=aggregate_s, server_recovery_s=server_recovery_s,
        coordinator_peak_rss_bytes=rss,
        client_peak_rss_bytes={str(i): max((r.get('stats') or {}).get('peak_rss_bytes', 0) for r in peer.records)
                               for i, peer in peers.items() if peer.records},
        application_bytes=sum(r['tx_application_bytes']+r['rx_application_bytes'] for r in protocol_records),
        application_tx_bytes=sum(r['tx_application_bytes'] for r in protocol_records),
        application_rx_bytes=sum(r['rx_application_bytes'] for r in protocol_records),
        setup_application_bytes=sum(r['tx_application_bytes']+r['rx_application_bytes'] for r in records if r['operation'] == 'initialize'),
        published_vector_sha256=published_sha, expected_vector_sha256=expected_sha,
        client_results=client_results, network=network, transport=settings['transport'],
        scope='real crypto and application frames; no SSH/TCP/IP wire overhead, no training/blockchain timing')
    (directory/'messages.jsonl').write_text(''.join(json.dumps(r, sort_keys=True, allow_nan=False)+'\n' for r in records))
    (directory/'result.json').write_text(json.dumps(row, indent=2, allow_nan=False)+'\n')
    return row
