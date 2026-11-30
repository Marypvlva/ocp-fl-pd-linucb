"""Length-delimited JSON + binary data over actual TCP or SSH stdio.

No pickle and no simulated crypto prices. Counters measure actual application
frames, including control/measurement envelopes. SSH/TCP/IP wire overhead is
outside this counter and is explicitly not presented as measured wire traffic.
"""
from hashlib import sha256
import json
import importlib.metadata
import math
import os
import platform
from pathlib import Path
import select
import struct
import time
import zlib

from .primitives import canonical


PREFIX = struct.Struct('>IQ')
MAX_META = 2*1024**2
MAX_PAYLOAD = 16*1024**2


def source_hashes():
    root = Path(__file__).resolve().parent
    paths = list(root.glob('*.py'))+list(root.glob('*.cjs'))+[root/'requirements.txt', root/'upstream.lock.json']
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(paths) if p.is_file()}


def runtime_versions():
    return dict(python=platform.python_version(), packages={name:importlib.metadata.version(name)
                for name in ('numpy','cryptography','pycryptodome')})


class Wire:
    def __init__(self, read_fd, write_fd, *, timeout=180., codec='zlib1', rate_MBps=0., delay_ms=0.):
        if codec not in ('none', 'zlib1') or not all(math.isfinite(v) and v >= 0 for v in (timeout, rate_MBps, delay_ms)) or timeout <= 0:
            raise ValueError('Invalid real transport configuration')
        self.read_fd, self.write_fd = read_fd, write_fd
        self.timeout, self.codec = timeout, codec
        self.rate, self.delay = rate_MBps*1_000_000, delay_ms/1000
        self.tx = self.rx = self.raw_payload_tx = self.raw_payload_rx = 0

    def _read(self, size, deadline):
        result = bytearray()
        while len(result) < size:
            left = deadline-time.monotonic()
            if left <= 0 or not select.select([self.read_fd], [], [], left)[0]:
                raise TimeoutError('Peer response deadline exceeded')
            part = os.read(self.read_fd, min(65536, size-len(result)))
            if not part:
                raise EOFError('Participant disconnected')
            self.rx += len(part)
            result.extend(part)
        return bytes(result)

    def send(self, meta, payload=b''):
        if len(payload) > MAX_PAYLOAD:
            raise ValueError('Payload too large')
        encoded = zlib.compress(payload, 1) if payload and self.codec == 'zlib1' else payload
        header = canonical(dict(meta=meta, codec=self.codec, raw_length=len(payload)))
        if len(header) > MAX_META:
            raise ValueError('Metadata too large')
        frame = PREFIX.pack(len(header), len(encoded))+header+encoded
        start = time.monotonic()
        if self.delay:
            time.sleep(self.delay)
        sent = 0
        deadline = start+self.timeout
        while sent < len(frame):
            if self.rate:
                wait = start+self.delay+min(sent+16384, len(frame))/self.rate-time.monotonic()
                if wait > 0:
                    time.sleep(min(wait, max(0., deadline-time.monotonic())))
            left = deadline-time.monotonic()
            if left <= 0 or not select.select([], [self.write_fd], [], left)[1]:
                raise TimeoutError('Send deadline exceeded')
            size = os.write(self.write_fd, frame[sent:sent+16384])
            if not size:
                raise EOFError('Write to disconnected participant')
            sent += size; self.tx += size
        self.raw_payload_tx += len(payload)

    def receive(self):
        deadline = time.monotonic()+self.timeout
        meta_size, encoded_size = PREFIX.unpack(self._read(PREFIX.size, deadline))
        if meta_size > MAX_META or encoded_size > MAX_PAYLOAD:
            raise ValueError('Oversized frame')
        header = json.loads(self._read(meta_size, deadline))
        raw_length = header['raw_length']
        if type(raw_length) is not int or not 0 <= raw_length <= MAX_PAYLOAD:
            raise ValueError('Invalid raw payload size')
        payload = self._read(encoded_size, deadline)
        if header['codec'] == 'zlib1' and payload:
            decoder = zlib.decompressobj()
            decoded = decoder.decompress(payload, raw_length+1)
            if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
                raise ValueError('Invalid compressed frame')
            payload = decoded
        elif header['codec'] not in ('none', 'zlib1'):
            raise ValueError('Unknown frame codec')
        if len(payload) != raw_length:
            raise ValueError('Decompressed length mismatch')
        self.raw_payload_rx += len(payload)
        return header['meta'], payload
