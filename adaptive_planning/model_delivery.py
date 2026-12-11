"""Exact model cache references and lossless differences for certified tasks."""

from hashlib import sha256
import math
from threading import Lock
import zlib

import numpy as np

from .tcp_transport import MAX_PAYLOAD
from .training import Q_SCALE


XOR_DELIVERY = 'xor'
STEP_DELIVERY = 'integer_step'


def xor_payload(left, right):
    if len(left) != len(right):
        raise ValueError('Different model payload dimensions')
    return np.bitwise_xor(np.frombuffer(left, dtype=np.uint8),
                          np.frombuffer(right, dtype=np.uint8)).tobytes()


def encoded_bytes(payload):
    return min(len(payload), len(zlib.compress(payload, 1))) if payload else 0


def _apply_integer_step(base, step, rate):
    weights = np.frombuffer(base, dtype='<f8')
    return (weights - rate * (step.astype(float) / Q_SCALE)).astype('<f8').tobytes()


def integer_step_payload(base, target, rate):
    """Represent two float64 models as int32 steps and an optional exact residual."""
    if not base or len(base) != len(target) or len(base) % 8:
        return None
    before = np.frombuffer(base, dtype='<f8')
    after = np.frombuffer(target, dtype='<f8')
    with np.errstate(over='ignore', invalid='ignore'):
        step = np.rint(((before - after) / rate) * Q_SCALE)
    limits = np.iinfo(np.int32)
    if not np.all((step >= limits.min) & (step <= limits.max)):
        return None
    step = step.astype('<i4')
    residual = xor_payload(_apply_integer_step(base, step, rate), target)
    return step.tobytes() + (residual if np.any(np.frombuffer(residual, dtype=np.uint8)) else b'')


def _decode_integer_step(base, frame, rate):
    step_size = len(base) // 2
    if (not base or len(base) % 8 or len(frame) not in (step_size, step_size+len(base))
            or type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0):
        raise ValueError('Invalid integer model step')
    step = np.frombuffer(frame, dtype='<i4', count=step_size//4)
    model = _apply_integer_step(base, step, rate)
    return xor_payload(model, frame[step_size:]) if len(frame) > step_size else model


class ConfirmedModels:
    """Only acknowledgements from the current wire session carry forward."""

    def __init__(self, *, step_rate=None):
        if step_rate is not None and (type(step_rate) not in (int, float)
                                     or not math.isfinite(step_rate) or step_rate <= 0):
            raise ValueError('Invalid model step rate')
        self.step_rate = step_rate
        self.session = None
        self.by_worker = {}

    def plan(self, session, selected, payload):
        if self.session != session:
            self.session = session
            self.by_worker.clear()
        model_hash = sha256(payload).hexdigest()
        raw_size = encoded_bytes(payload)
        offers, frames, sizes = {}, {}, {}
        patches = {}
        for worker in selected:
            base_hash, base = self.by_worker.get(worker, (None, None))
            mode, frame, size = 'full', payload, raw_size
            if base_hash == model_hash:
                mode, frame, size = 'reference', b'', 0
            elif base is not None:
                if base_hash not in patches:
                    patch = xor_payload(payload, base)
                    patch_size = encoded_bytes(patch)
                    patch_mode = XOR_DELIVERY
                    if self.step_rate is not None:
                        step = integer_step_payload(base, payload, self.step_rate)
                        if step is not None and len(step) <= MAX_PAYLOAD:
                            step_size = encoded_bytes(step)
                            if step_size < patch_size:
                                patch_mode, patch, patch_size = STEP_DELIVERY, step, step_size
                    patches[base_hash] = patch_mode, patch, patch_size
                patch_mode, patch, patch_size = patches[base_hash]
                if patch_size < raw_size:
                    mode, frame, size = patch_mode, patch, patch_size
            offer = dict(mode=mode, base_sha256=base_hash if mode != 'full' else None)
            if mode == STEP_DELIVERY:
                offer['learning_rate'] = self.step_rate
            offers[str(worker)] = offer
            frames[worker] = frame
            sizes[str(worker)] = size
        return offers, frames, sizes

    def observe(self, selected, payload, acknowledged):
        if (type(acknowledged) is not list or any(type(i) is not int for i in acknowledged)
                or sorted(set(acknowledged)) != acknowledged or not set(acknowledged) <= set(selected)):
            raise ValueError('Cache acknowledgements must come from the certified roster')
        model_hash = sha256(payload).hexdigest()
        for worker in selected:
            if worker in acknowledged:
                self.by_worker[worker] = model_hash, payload
            elif self.by_worker.get(worker, (None, None))[0] != model_hash:
                # The worker may have stored the new model even if its reply was lost.
                self.by_worker.pop(worker, None)


class WorkerModels:
    """Retain the base for a retransmission and fence late overwrites."""

    def __init__(self):
        self.payloads = {}
        self.latest_round = 0
        self.lock = Lock()

    def load(self, frame, offer, expected, round_id):
        with self.lock:
            mode = offer['mode']
            if mode == 'full':
                payload = frame
            elif mode in ('reference', XOR_DELIVERY, STEP_DELIVERY):
                base = self.payloads.get(offer['base_sha256'])
                if base is None or (mode == 'reference' and frame):
                    raise ValueError('Unknown or invalid model cache reference')
                if mode == STEP_DELIVERY:
                    payload = _decode_integer_step(base, frame, offer.get('learning_rate'))
                else:
                    payload = base if mode == 'reference' else xor_payload(base, frame)
            else:
                raise ValueError('Unknown model delivery mode')
            if sha256(payload).hexdigest() != expected:
                raise ValueError('Reconstructed model differs from certified input')
            if round_id >= self.latest_round:
                self.latest_round = round_id
                self.payloads.pop(expected, None)
                self.payloads[expected] = payload
                if len(self.payloads) > 2:
                    del self.payloads[next(iter(self.payloads))]
            return payload
