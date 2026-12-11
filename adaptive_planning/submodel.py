"""A common MLP slice and a projection context for one certified FL task."""

from hashlib import sha256
import json
from types import SimpleNamespace
import zlib

import numpy as np

from .tcp_runtime import EdgeService, WorkerService, flatten_model, make_model, require
from .local_training import LOCAL_STEPS


WIDTHS = (128, 256, 512)
FULL_WIDTH = WIDTHS[-1]


def coordinates(round_id, width):
    if type(round_id) is not int or round_id < 1 or width not in WIDTHS:
        raise ValueError('Invalid submodel shape or round')
    offset = (round_id - 1) * WIDTHS[0]
    return np.sort((offset + np.arange(width)) % FULL_WIDTH)


def extract(model, round_id, width):
    indices = coordinates(round_id, width)
    w1, b1, w2, b2 = model.params
    active = make_model(hidden=width, learning_rate=model.learning_rate)
    active.params = [w1[:, indices].copy(), b1[indices].copy(),
                     w2[indices, :].copy(), b2.copy()]
    return active


def choices(model, round_id):
    return {f'w{w}': extract(model, round_id, w) for w in WIDTHS}


def broadcast_sizes(models, sample_size):
    return {
        action: sample_size * (len(zlib.compress(flatten_model(model), 1)) + 2048)
        for action, model in models.items()
    }


def apply(model, active, round_id, width):
    indices = coordinates(round_id, width)
    w1, b1, w2, b2 = model.params
    w1[:, indices], b1[indices], w2[indices, :], b2[:] = active.params


def digest(record):
    return sha256(json.dumps(record, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def make_task(ticket, width, model_sha256, active, *, local_steps=None, model_delivery=None):
    round_id = ticket['round']
    task = dict(
        round=round_id, selected=ticket['selected'], certificate_sha256=digest(ticket),
        model_sha256=model_sha256, width=width,
        coordinates=coordinates(round_id, width).tolist(),
        payload_sha256=sha256(flatten_model(active)).hexdigest(),
    )
    if local_steps is not None:
        if type(local_steps) is not int or local_steps not in LOCAL_STEPS:
            raise ValueError('Invalid local step count')
        task.update(local_steps=local_steps, local_learning_rate=active.learning_rate)
    if model_delivery is not None:
        task['model_delivery'] = model_delivery
    return task


def proof_session(wire_session, task):
    return sha256(b'OCP-FL/submodel/v1' + bytes.fromhex(wire_session)
                  + bytes.fromhex(digest(task))).digest()[:16]


class SubmodelRole:
    """Install tasks over the launcher pipe while preserving the original role keys."""

    def __init__(self, identity, template):
        self.identity = identity
        self.template = template
        self.compute_delay_s = 0.
        self.active = None
        self.cached_inputs = None

    def configure(self, task):
        from .ba_transport import CachedWorker

        ridge = task.get('ridge_workload')
        if ridge is None:
            require(task['coordinates'] == coordinates(task['round'], task['width']).tolist(),
                    'Unexpected coordinates for the rotating submodel')
        else:
            from .ridge_statistics import RidgeStatistics, dataset_digest

            require(set(ridge) == {'width', 'seed', 'bandwidth', 'distance'}, 'Unexpected ridge task specification')
            model = RidgeStatistics(**ridge)
            require(sha256(flatten_model(model)).hexdigest() == task['payload_sha256'],
                    'Ridge feature map differs from the certified workload')
        require(self.active is None or self.active[0]['round'] < task['round'], 'Stale submodel task')
        chosen = task['selected']
        require(isinstance(chosen, list) and len(chosen) == 2 and len(set(chosen)) == 2
                and all(type(i) is int and 0 <= i < 4 for i in chosen), 'Invalid certified roster')
        for field in ('certificate_sha256', 'model_sha256', 'payload_sha256'):
            require(len(bytes.fromhex(task[field])) == 32, 'Invalid submodel task digest')
        delivery = task.get('model_delivery')
        if delivery is not None:
            require(set(delivery) == {str(i) for i in chosen}, 'Unexpected model delivery roster')
        if 'local_steps' in task:
            lr = task['local_learning_rate']
            require(type(task['local_steps']) is int and task['local_steps'] in LOCAL_STEPS
                    and type(lr) in (float, int) and np.isfinite(lr) and lr > 0,
                    'Invalid local training specification')
        if self.identity.startswith('w'):
            width = task['width'] if ridge is None else ridge['width']
            group, total = self.template.group, self.template.total_examples
            partition = task.get('ridge_partition')
            if partition is not None:
                require(ridge is not None and set(partition) == {'job', 'start', 'stop', 'witnesses'},
                        'Unexpected dataset partition specification')
                start, stop, witnesses = partition['start'], partition['stop'], partition['witnesses']
                require(type(start) is int and type(stop) is int and 0 <= start < stop <= len(group[1])
                        and len(witnesses) == 4, 'Invalid dataset partition bounds')
                group = tuple(values[start:stop] for values in group)
                require(dataset_digest(group) == witnesses[int(self.identity[1:])],
                        'Local dataset differs from the certified partition')
                total = len(witnesses)*(stop-start)
            worker = WorkerService(self.identity, group, total, width)
            if ridge is not None:
                worker.model = model
            worker.worker.private_key = self.template.worker.private_key
            worker.worker.public_key = self.template.worker.public_key
            service = CachedWorker(worker)
            if delivery is not None and int(self.identity[1:]) in chosen:
                from .model_delivery import WorkerModels

                if self.cached_inputs is None:
                    self.cached_inputs = WorkerModels()
                offer = delivery[self.identity[1:]]
                service.payload_loader = lambda payload: self.cached_inputs.load(
                    payload, offer, task['payload_sha256'], task['round'],
                )
            if 'local_steps' in task:
                worker.local_steps = task['local_steps']
                worker.local_step_delay_s = self.compute_delay_s
                worker.model.learning_rate = task['local_learning_rate']
            else:
                service.compute_delay_s = self.compute_delay_s
        else:
            dimension = 75*task['width']+10 if ridge is None else model.nparam
            service = EdgeService(self.identity, self.template.workers, dimension, self.template.rpc_timeout)
        self.active = task, service
        return digest(task)

    def handle(self, header, payload, server):
        require(self.active is not None, 'No installed submodel task')
        task, service = self.active
        require(header['round'] == task['round'], 'Request differs from the active submodel round')
        if self.identity.startswith('w'):
            require(int(self.identity[1:]) in task['selected'], 'Worker excluded by the certificate')
            if header['kind'] == 'compute' and 'model_delivery' not in task:
                require(sha256(payload).hexdigest() == task['payload_sha256'], 'Wrong submodel inputs')
        else:
            require(header['body'].get('worker_ids') == task['selected'], 'Wrong aggregate roster')
        scoped = SimpleNamespace(**vars(server), proof_session=proof_session(server.session, task))
        return service.handle(header, payload, scoped)
