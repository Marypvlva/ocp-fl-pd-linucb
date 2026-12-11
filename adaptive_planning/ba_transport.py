"""Opt-in BA transport: prior audited lossless codec, native socket pacing and
idempotent compute receipt recovery. Original signatures/verifiers are reused.
"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import math
import os
import struct
import sys
import threading
import time
import zlib

import numpy as np

from adaptive_planning import tcp_transport as tr
from adaptive_planning.tcp_runtime import MAX_UPDATE, BLOCKS, flatten_model
from adaptive_planning.distributed import RemoteCluster
from adaptive_planning.distributed_control import ControlClient
from adaptive_planning.lease_guard import DistributedShaper
from adaptive_planning.clock import now

CODECS = {}
ACTIVE = None
CODEC = defaultdict(Counter)
CONTROL = Counter()
WIRE = struct.Struct('!4sBI')
ORIGINAL_ENCODE = tr.encode
ORIGINAL_RECEIVE = tr.receive_message
ORIGINAL_SNAPSHOT = tr.Meter.snapshot
INSTALLED = False


def configure(session, codec):
    global ACTIVE
    if codec not in ('raw', 'zlib1'):
        raise ValueError('Unknown precommitted codec')
    CODECS[session] = codec
    ACTIVE = session


def encode(header, payload, key):
    cpu = time.thread_time()
    raw_size = len(payload)
    if payload and CODECS.get(header['session'], 'raw') == 'zlib1':
        compressed = zlib.compress(payload, 1)
        packed = len(compressed) < len(payload)
        payload = WIRE.pack(b'OCPZ', int(packed), raw_size) + (compressed if packed else payload)
    c = CODEC[header['session'], header['round']]
    c['codec_encode_cpu_s'] += time.thread_time() - cpu
    c['payload_raw_tx_bytes'] += raw_size
    c['payload_encoded_tx_bytes'] += len(payload)
    return ORIGINAL_ENCODE(header, payload, key)


def receive(*args, **kwargs):
    header, payload = ORIGINAL_RECEIVE(*args, **kwargs)  # Authenticate BEFORE expansion.
    cpu = time.thread_time()
    if payload and CODECS.get(header['session'], 'raw') == 'zlib1':
        tr.require(len(payload) >= WIRE.size, 'Missing negotiated codec envelope')
        magic, flag, size = WIRE.unpack(payload[:WIRE.size])
        tr.require(magic == b'OCPZ' and flag in (0, 1) and size <= tr.MAX_PAYLOAD,
                   'Invalid negotiated codec envelope')
        data = payload[WIRE.size:]
        if flag:
            decoder = zlib.decompressobj()
            try:
                data = decoder.decompress(data, size + 1)
            except zlib.error as exc:
                raise tr.ProtocolError('Invalid lossless stream') from exc
            tr.require(decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail,
                       'Incomplete or oversized lossless stream')
        tr.require(len(data) == size, 'Lossless length mismatch')
        payload = data
    CODEC[header['session'], header['round']]['codec_decode_cpu_s'] += time.thread_time() - cpu
    return header, payload


def snapshot(self, round_id):
    result = ORIGINAL_SNAPSHOT(self, round_id)
    result.update(CODEC[ACTIVE, round_id])
    result['process_cpu_total_s'] = time.process_time()
    result['https_plaintext_cumulative'] = dict(CONTROL)
    return result


def install():
    global INSTALLED
    if INSTALLED:return
    INSTALLED=True
    tr.encode = encode
    tr.receive_message = receive
    tr.Meter.snapshot = snapshot
    # tcp_runtime imports receive_message by name.
    import adaptive_planning.tcp_runtime as runtime
    runtime.receive_message = receive


class CountedReader:
    def __init__(self, raw): self.raw = raw
    def __getattr__(self, name): return getattr(self.raw, name)
    def read(self, *args):
        value = self.raw.read(*args); CONTROL['rx_bytes'] += len(value); return value
    def read1(self, *args):
        value = self.raw.read1(*args); CONTROL['rx_bytes'] += len(value); return value
    def readline(self, *args):
        value = self.raw.readline(*args); CONTROL['rx_bytes'] += len(value); return value
    def readinto(self, buf):
        n = self.raw.readinto(buf); CONTROL['rx_bytes'] += n or 0; return n


class CountedResponse(http.client.HTTPResponse):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fp = CountedReader(self.fp)


class CountedHTTPS(http.client.HTTPSConnection):
    response_class = CountedResponse
    def send(self, data):
        try:
            super().send(data)
        except OSError:
            CONTROL['uncertain_partial_sends'] += 1
            raise
        CONTROL['tx_bytes'] += len(data)


def https_connection(self, timeout):
    if self.parsed.scheme != 'https': raise ValueError('Measurement requires verified HTTPS')
    return CountedHTTPS(self.parsed.hostname, self.parsed.port, timeout=timeout, context=self.context)


def install_https():
    ControlClient._connection = https_connection


def compute_digest(body,payload):
    return hashlib.sha256(json.dumps(body,sort_keys=True,separators=(',',':')).encode()+payload).hexdigest()


class CachedWorker:
    """Cache only the current original compute reply, including its disclosure class.

    A resumed request cannot change the method, model, selected example count,
    round, session or any original option. It never recomputes an accepted update.
    """
    def __init__(self,service):
        self.service=service;self.lock=threading.Lock();self.cached=None
        self.compute_delay_s=0.
        self.payload_loader=None

    def handle(self,header,payload,server):
        if header['kind'] not in ('compute','resume_compute'):
            return self.service.handle(header,payload,server)
        with self.lock:
            if header['kind']=='compute':
                if self.compute_delay_s:time.sleep(self.compute_delay_s)
                expanded=self.payload_loader(payload) if self.payload_loader is not None else payload
                result=self.service.handle(header,expanded,server)
                self.cached=(header['session'],header['round'],compute_digest(header['body'],payload),result)
                return result
            tr.require(header['sender']=='coordinator' and not payload,'Resume requires coordinator')
            tr.exact_fields(header['body'],{'request_sha256'})
            digest=header['body']['request_sha256'];tr.hex_bytes(digest,32)
            current=getattr(self.service,'round_id',0)
            tr.require(header['round']>=current,'Stale compute receipt request')
            if self.cached and header['round']==self.cached[1]:
                tr.require((header['session'],header['round'],digest)==self.cached[:3],
                           'Compute receipt context differs')
                return self.cached[3]
            return {'resume_ready':False},b''


class FrameShaper(DistributedShaper):
    """Real chunk pacing before socket.send; no post-hoc time/cost synthesis.

    Per-role caps are controlled software caps, not claims of independent NICs.
    Actual shared-host and shared-link contention remains present.
    """
    def __init__(self,budget,guard=None):
        super().__init__(budget,guard);self.lock=threading.Lock();self.next={};self.config={}

    def configure(self,config):
        rates=config.get('rates',{})
        delay=config.get('delay_ms',0.)
        if (not isinstance(rates,dict) or any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in rates.values())
                or type(delay) not in (int,float) or not math.isfinite(delay) or not 0<=delay<=1000):
            raise ValueError('Invalid BA socket pacing configuration')
        with self.lock:self.config=dict(rates=dict(rates),delay_ms=float(delay));self.next={}

    def limited(self,header):
        return header['round']>0 and self.config.get('rates',{}).get(header['recipient'],
            self.config.get('rates',{}).get('*',0.))>0

    def _wait(self,seconds,deadline):
        left=tr.remaining(deadline)
        time.sleep(min(max(0.,seconds),left));tr.remaining(deadline)

    def latency(self,header,deadline):
        if header['round'] and self.config.get('delay_ms',0.):
            self._wait(self.config['delay_ms']/1000,deadline)

    def pace(self,header,size,deadline):
        with self.lock:
            # One wildcard rate shares all outgoing traffic of a process.
            rates=self.config['rates'];key=header['recipient'] if header['recipient'] in rates else '*'
            rate=rates[key]*1e6
            end=max(now(),self.next.get(key,0.))+size/rate
            self.next[key]=end
        self._wait(end-now(),deadline)


class BACluster(RemoteCluster):
    def __init__(self,*args,ba_control,**kwargs):
        self.ba_control=ba_control;self.profile={};self.repair_calls=[]
        super().__init__(*args,**kwargs)

    def _command(self,host):
        if host=='local':
            return [sys.executable,'-m','adaptive_planning.ba_node'],dict(os.environ,
                ADAPTIVE_CLOCK='wall',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONUNBUFFERED='1')
        import shlex
        target=f'{self.ssh_user}@{host}' if self.ssh_user else host
        script=(f'cd {shlex.quote(self.remote_dir)} && ADAPTIVE_CLOCK=wall OPENBLAS_NUM_THREADS=1 '
                f'OMP_NUM_THREADS=1 {shlex.quote(self.remote_python)} -m adaptive_planning.ba_node')
        return ['ssh',*self.ssh_options,target,script],None

    def _spec(self,name,args):
        spec=super()._spec(name,args)
        spec['ba_control']=dict(self.ba_control,owner=name,keys={name:self.ba_control['keys'][name]})
        spec['source_hashes']=self.ba_control['source_hashes']
        # Reuse the existing fixed public role ports and pinned hosts on the cloud.
        if self.placement[name]!='local':
            spec['port']=23000+(int(name[1:]) if name.startswith('w') else 16+int(name[1:]))
            spec['require_chrony']=True
        return spec

    def configure_roles(self,configs):
        pending={}
        for name,body in configs.items():
            self.sequence+=1;pending[name]=self.sequence
            self.remote[name].stdin.write(json.dumps(dict(ba_setup=body,seq=self.sequence))+'\n')
            self.remote[name].stdin.flush()
        deadline=time.monotonic()+self.control_timeout
        for name,seq in pending.items():
            reply=self.replies[name].get(timeout=max(.01,deadline-time.monotonic()))
            tr.require(reply is not None and reply.get('seq')==seq and reply.get('ba_ready') is True,
                       f'BA role configuration failed at {name}')
            task = configs[name].get('submodel_task')
            if task is not None:
                from .submodel import digest
                tr.require(reply.get('task_sha256') == digest(task), f'Submodel acknowledgement differs at {name}')

    def parallel(self,calls,deadline):
        if not calls:return {},[]
        compute=all(c[1]=='compute' for c in calls)
        aggregate=all(c[1]=='aggregate' for c in calls)
        if compute:
            phase=min(deadline,now()+self.profile.get('compute_window',.5))
        elif aggregate:
            phase=min(deadline,now()+self.profile.get('aggregate_window',.5))
        else:phase=deadline
        results,errors=super().parallel(calls,phase)
        if compute and self.profile.get('retry_compute'):
            missing=[c for c in calls if c[0] not in results and
                     not any(e.startswith(c[0]+': RemoteError:') for e in errors)]
            if missing and deadline-now()>.05:
                resumed,more=super().parallel([(c[0],'resume_compute',
                    {'request_sha256':compute_digest(c[2],c[3])},b'') for c in missing],
                    min(deadline,now()+self.profile.get('resume_window',.2)))
                errors.extend(more);fresh=[]
                for call in missing:
                    answer=resumed.get(call[0])
                    if answer and answer[0][0]!={'resume_ready':False}:results[call[0]]=answer
                    elif answer:fresh.append(call)
                    else:fresh.append(call)
                if fresh and deadline-now()>.05:
                    recovered,more=super().parallel(fresh,deadline)
                    results.update(recovered);errors.extend(more)
                self.repair_calls.append(dict(round=self.round_id,stage='compute',nodes=[c[0] for c in missing]))
        if aggregate and self.profile.get('retry_edge') and {c[0] for c in calls}=={'e0','e1'}:
            missing=[c for c in calls if c[0] not in results]
            if missing and deadline-now()>.05:
                recovered,more=super().parallel([(f'e{int(c[0][1:])+2}',*c[1:]) for c in missing],deadline)
                results.update(recovered);errors.extend(more)
                self.repair_calls.append(dict(round=self.round_id,stage='edge',nodes=[c[0] for c in missing]))
        return results,errors

    def process_cpu(self):
        def one(name):
            body,_=self.call(name,0,'stats',{'round':max(1,self.round_id)})
            return name,body
        with ThreadPoolExecutor(max_workers=8) as pool:self.counter_sample=dict(pool.map(one,self.peers))
        result={n:b['process_cpu_total_s'] for n,b in self.counter_sample.items()}
        result['coordinator']=time.process_time();self.counter_sample['coordinator']=self.meter.snapshot(max(1,self.round_id))
        return result





def direct_exact(cluster, model, ticket, deadline_s):
    """Full signed-update aggregation at coordinator, with the original exact verifier."""
    from adaptive_planning import crypto_baseline as baseline
    from adaptive_planning.clock import now
    from adaptive_planning.tcp_runtime import RoundResult
    selected = cluster.selection_authority.authorize(ticket, cluster.round_id + 1, len(cluster.groups))
    cluster.round_id += 1
    result = RoundResult()
    start = time.perf_counter(); deadline = now() + deadline_s
    initial = [p.copy() for p in model.params]
    total = sum(len(cluster.groups[i][1]) for i in selected)
    result.metrics.update(action='direct_exact', selected_workers=list(selected),
                          compute_completed=False, aggregate_completed=False,
                          verification_completed=False, verification_cpu_s=0.,
                          edge_cpu_sum_s=0., gradient_cpu_sum_s=0.,
                          proof_prepare_cpu_sum_s=0., accepted_check='exact_full')
    try:
        responses, errors = cluster.parallel([
            (f'w{i}', 'compute', dict(method='B', selected_examples=total,
                missing_projection=False, missing_compute=False,
                missing_full_update=False, projection_failure_delay_s=0.), flatten_model(model))
            for i in selected], deadline)
        result.errors.extend(errors)
        tr.require(set(responses) == {f'w{i}' for i in selected}, 'Missing selected full update')
        packets = []
        for name, ((body, data), _) in responses.items():
            tr.require(len(data) == cluster.dimension * 8 + 64, 'Wrong signed update length')
            packets.append(baseline.SignedUpdate(int(name[1:]), bytes.fromhex(cluster.session),
                1, cluster.round_id, cluster.dimension, data[:-64], data[-64:]))
            result.metrics['gradient_cpu_sum_s'] += body['gradient_cpu_s']
            result.metrics['proof_prepare_cpu_sum_s'] += body['prepare_cpu_s']
        result.metrics['compute_completed'] = True
        cpu = time.thread_time()
        # Untrusted candidate formation is followed by the ORIGINAL signature/sum check.
        candidate = np.stack([np.frombuffer(p.payload, dtype='<i8') for p in packets]).sum(axis=0, dtype=np.int64)
        verified = baseline.verify_and_reconstruct(packets,
            {i: cluster.public_keys[i] for i in selected}, bytes.fromhex(cluster.session),
            1, cluster.round_id, np.array_split(candidate, min(BLOCKS, cluster.dimension)),
            vector_size=cluster.dimension, blocks=min(BLOCKS, cluster.dimension),
            max_abs_update=MAX_UPDATE)
        result.metrics['verification_cpu_s'] += time.thread_time() - cpu
        result.metrics['aggregate_completed'] = True
        tr.remaining(deadline)
        model.update(verified)
        tr.remaining(deadline)
        result.accepted=True; result.vector=verified
        result.metrics['verification_completed']=True
    except (ValueError, OSError) as exc:
        for p, old in zip(model.params, initial): p[:] = old
        result.errors.append(f'direct: {type(exc).__name__}: {exc}')
    result.metrics.update(round_wall_s=time.perf_counter()-start, accepted=int(result.accepted),
                          deadline_exceeded=int(now()>deadline))
    return result
