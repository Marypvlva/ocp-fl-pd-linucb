"""Separate processes locally; SSH launch is opt-in and never updates a host."""
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import select
import shlex
import socket
import subprocess
import sys
import time

from .wire import Wire, source_hashes,runtime_versions


ROOT = Path(__file__).resolve().parents[1]


class Endpoint:
    def __init__(self, index, directory, config, *, placement=None, queue_drained=False):
        if placement and not queue_drained:
            raise ValueError('Remote execution requires --queue-drained after the existing queue finishes')
        self.index = index
        self.directory = Path(directory)
        self.records = []
        self.channel = None
        self.stderr = (Path(directory)/f'client_{index}.stderr.log').open('w')
        rate = config.get('rate_MBps', [0.]*4)[index]
        delay = config.get('delay_ms', [0.]*4)[index]
        timeout = config.get('timeout_s', 180.)
        codec = config.get('codec', 'zlib1')
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   PYTHONUNBUFFERED='1')
        if placement:
            if not queue_drained:
                raise ValueError('Remote execution requires --queue-drained after the existing queue finishes')
            remote_dir = placement['remote_dir']
            if remote_dir.rstrip('/') == '/opt/research/ocp-fl-pd-linucb':
                raise ValueError('The live OCP-FL checkout is protected')
            if not remote_dir.startswith('/opt/research/ocp-crypto-benchmark'):
                raise ValueError('Remote run must use a separate /opt/research/ocp-crypto-benchmark* checkout')
            target = placement['clients'][str(index)]
            command = ' '.join([
                'cd', shlex.quote(remote_dir), '&&', 'OPENBLAS_NUM_THREADS=1', 'OMP_NUM_THREADS=1',
                shlex.quote(placement.get('python', '.venv/bin/python')), '-m', 'crypto_bench.worker',
                '--codec', codec, '--timeout', str(timeout)])
            args = ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=10',
                    *placement.get('ssh_options', []), target, command]
            self.process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=self.stderr, bufsize=0, cwd=ROOT, env=env)
            self.wire = Wire(self.process.stdout.fileno(), self.process.stdin.fileno(),
                             codec=codec, timeout=timeout, rate_MBps=rate, delay_ms=delay)
            self.kind = 'ssh-stdio'
        else:
            args = [sys.executable, '-m', 'crypto_bench.worker', '--tcp', '--codec', codec, '--timeout', str(timeout)]
            self.process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=self.stderr, bufsize=0, cwd=ROOT, env=env)
            capability = secrets.token_hex(32)
            self.process.stdin.write((capability+'\n').encode()); self.process.stdin.flush()
            if not select.select([self.process.stdout.fileno()], [], [], 30.)[0]:
                self.close(); raise TimeoutError('Local actor startup timed out')
            ready = json.loads(self.process.stdout.readline())
            self.channel = socket.create_connection(('127.0.0.1', ready['port']), timeout=30.)
            self.channel.setblocking(True)
            self.wire = Wire(self.channel.fileno(), self.channel.fileno(), codec=codec, timeout=timeout)
            self.wire.send(dict(capability=capability))
            response, _ = self.wire.receive()
            if response != {'ready': True}:
                raise ValueError('Local launch capability handshake failed')
            self.wire.rate, self.wire.delay = rate*1_000_000, delay/1000
            self.kind = 'local-tcp'

    def invoke(self, operation, args=None, payload=b''):
        tx, rx = self.wire.tx, self.wire.rx
        begin = time.perf_counter()
        meta = {}; data = b''; failure = None
        try:
            self.wire.send(dict(operation=operation, args=args or {}), payload)
            meta, data = self.wire.receive()
        except Exception as exc:
            failure = exc
        record=dict(client=self.index, operation=operation,
            tx_application_bytes=self.wire.tx-tx, rx_application_bytes=self.wire.rx-rx,
            request_payload_bytes=len(payload), response_payload_bytes=len(data),
            request_payload_sha256=sha256(payload).hexdigest(), response_payload_sha256=sha256(data).hexdigest(),
            invocation_wall_s=time.perf_counter()-begin, stats=meta.get('stats'),
            ok=meta.get('ok',False), error=str(failure) if failure else meta.get('error'),
            partial_frame=bool(failure),request=args or {},response=meta.get('result'))
        self.records.append(record)
        blob_dir=self.directory/'payloads';blob_dir.mkdir(exist_ok=True)
        for blob in (payload,data):
            if blob:
                path=blob_dir/sha256(blob).hexdigest()
                if not path.exists():path.write_bytes(blob)
        with (self.directory/f'client_{self.index}.messages.jsonl').open('a') as stream:
            stream.write(json.dumps(record,sort_keys=True,allow_nan=False)+'\n')
            stream.flush();os.fsync(stream.fileno())
        if failure:raise failure
        if not meta['ok']:
            raise ValueError(f'client {self.index}/{operation}: {meta["error_type"]}: {meta["error"]}')
        if operation == 'initialize' and meta['stats']['source_sha256'] != source_hashes():
            raise ValueError('Client source hashes differ from coordinator')
        if operation == 'initialize' and meta['stats']['runtime_versions'] != runtime_versions():
            raise ValueError('Client Python/dependency versions differ from coordinator')
        return meta.get('result'), data

    def close(self):
        process = getattr(self, 'process', None)
        if process is not None:
            if process.poll() is None:
                try:
                    self.invoke('close')
                except Exception:
                    pass
                try:
                    process.wait(timeout=5.)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=5.)
                    except subprocess.TimeoutExpired:
                        process.kill(); process.wait(timeout=5.)
            for stream in (process.stdin, process.stdout):
                if stream:
                    stream.close()
        if self.channel:
            self.channel.close(); self.channel = None
        self.stderr.close()

    def disconnect(self):
        """Actually terminate this benchmark-owned client and observe transport EOF."""
        start=time.perf_counter();rx=self.wire.rx
        if self.process.poll() is None:
            self.process.terminate()
            try:self.process.wait(timeout=5.)
            except subprocess.TimeoutExpired:
                self.process.kill();self.process.wait(timeout=5.)
        observed=None
        try:self.wire.receive()
        except (EOFError,OSError,TimeoutError) as exc:observed=type(exc).__name__
        if observed is None:raise ValueError('Disconnected client unexpectedly returned a protocol message')
        self.records.append(dict(client=self.index,operation='disconnect_detection',
            tx_application_bytes=0,rx_application_bytes=self.wire.rx-rx,
            request_payload_bytes=0,response_payload_bytes=0,
            request_payload_sha256=sha256(b'').hexdigest(),response_payload_sha256=sha256(b'').hexdigest(),
            invocation_wall_s=time.perf_counter()-start,stats=None,ok=False,error=observed,
            partial_frame=False,request={},response=None))
        return dict(observation=observed,detection_s=time.perf_counter()-start)
