"""Isolated logical client. Local TCP or explicitly launched SSH stdio only."""
import argparse
import hmac
import json
import os
import resource
import socket
import sys
import time

from .client import Client
from .wire import Wire, source_hashes,runtime_versions


def memory():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_maxrss*(1 if sys.platform == 'darwin' else 1024)


def serve(wire):
    client = Client()
    while True:
        try:
            request, payload = wire.receive()
        except EOFError:
            return
        operation = request['operation']
        if operation == 'close':
            wire.send(dict(ok=True, result=dict(peak_rss_bytes=memory())))
            return
        start = time.perf_counter(); cpu = time.process_time()
        try:
            result, data = client.dispatch(operation, request['args'], payload)
            stats = dict(wall_s=time.perf_counter()-start, cpu_s=time.process_time()-cpu,
                         peak_rss_bytes=memory(), phase=operation)
            if operation == 'initialize':
                stats['source_sha256'] = source_hashes()
                stats['runtime_versions'] = runtime_versions()
            wire.send(dict(ok=True, result=result, stats=stats), data)
            if operation == 'initialize':
                config = request['args'].get('network', {})
                wire.rate = config.get('rate_MBps', 0.)*1_000_000
                wire.delay = config.get('delay_ms', 0.)/1000
        except Exception as exc:
            client.stage = 'failed'
            wire.send(dict(ok=False, error_type=type(exc).__name__, error=str(exc),
                           stats=dict(wall_s=time.perf_counter()-start, cpu_s=time.process_time()-cpu,
                                      peak_rss_bytes=memory(), phase=operation)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tcp', action='store_true')
    p.add_argument('--codec', choices=['none', 'zlib1'], default='zlib1')
    p.add_argument('--timeout', type=float, default=180.)
    args = p.parse_args()
    if args.tcp:
        token = sys.stdin.readline().strip()
        if len(token) != 64:
            raise ValueError('Missing private launch capability')
        with socket.create_server(('127.0.0.1', 0)) as server:
            server.settimeout(30.)
            print(json.dumps(dict(port=server.getsockname()[1])), flush=True)
            conn, _ = server.accept()
            with conn:
                wire = Wire(conn.fileno(), conn.fileno(), codec=args.codec, timeout=args.timeout)
                hello, data = wire.receive()
                if data or not hmac.compare_digest(hello.get('capability', ''), token):
                    raise ValueError('Incorrect local launch capability')
                wire.send(dict(ready=True))
                serve(wire)
    else:
        serve(Wire(sys.stdin.fileno(), sys.stdout.fileno(), codec=args.codec, timeout=args.timeout))


if __name__ == '__main__':
    # Constrain implicit numerical libraries without affecting another process.
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    main()
