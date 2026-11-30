"""One immutable file of identical integer updates for every protocol."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def create(path, *, seed=20261130, kind='ocp-gradient', dimension=38410, partition='iid'):
    path = Path(path)
    if path.suffix!='.npy':raise ValueError('Fixture output must have .npy extension')
    if path.exists() or path.with_suffix('.json').exists():
        raise ValueError('Fixture already exists; choose a new path')
    if kind == 'ocp-gradient':
        if dimension != 38410:
            raise ValueError('Frozen hidden=512 model has exactly 38,410 parameters')
        from adaptive_planning.training import make_workers
        from adaptive_planning.tcp_runtime import make_model
        from adaptive_planning.training import Q_SCALE
        groups, _, _ = make_workers(4)
        if partition=='non_iid':
            x=np.concatenate([x for x,_ in groups]);y=np.concatenate([y for _,y in groups])
            order=np.argsort(y,kind='stable')
            groups=[(x[ix],y[ix]) for ix in np.array_split(order,4)]
        elif partition!='iid':raise ValueError('Unknown partition')
        model = make_model(seed, 512, .0625)
        if model.nparam != dimension:
            raise ValueError('Unexpected frozen model dimension')
        total = sum(len(y) for _, y in groups)
        updates = np.stack([np.rint(model.gradient(x, y)*(len(y)/total)*Q_SCALE).astype('<i8') for x, y in groups])
        provenance = dict(kind=kind, hidden=512, learning_rate=.0625, partition=partition,
                          quantization=Q_SCALE, weighting='four equal-role dataset shares; summed quantized updates',
                          frozen_author_sample_size=2,benchmark_data_contributors=4,
                          scope='same frozen model/gradient function, four-party input fixture; not a k=2 OCP round')
    elif kind == 'synthetic':
        if not 1 <= dimension <= 100_000:
            raise ValueError('Invalid fixture dimension')
        updates = np.random.default_rng(seed).integers(-1000, 1001, size=(4, dimension), dtype=np.int64).astype('<i8')
        provenance = dict(kind=kind, scope='synthetic signed-int64 protocol fixture, no training claim')
    else:
        raise ValueError('Unknown fixture kind')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        np.save(stream, updates, allow_pickle=False)
    meta = dict(schema='ocp-crypto-fixture/1', file=path.name, sha256=sha256(path.read_bytes()).hexdigest(),
                clients=4, dimension=dimension, dtype='<i8', seed=seed, provenance=provenance,
                rows_sha256=[sha256(row.tobytes()).hexdigest() for row in updates])
    path.with_suffix('.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2)+'\n')
    return meta


def load(path):
    path = Path(path)
    meta = json.loads(path.with_suffix('.json').read_text())
    if sha256(path.read_bytes()).hexdigest() != meta['sha256']:
        raise ValueError('Input fixture hash mismatch')
    values = np.load(path, allow_pickle=False)
    if values.shape != (4, meta['dimension']) or values.dtype != np.dtype('<i8'):
        raise ValueError('Fixture shape/type mismatch')
    if [sha256(row.tobytes()).hexdigest() for row in values] != meta['rows_sha256']:
        raise ValueError('Fixture row hash mismatch')
    if np.any(np.abs(values.astype(object)) >= 2**60):
        raise ValueError('Fixture exceeds the common nonwrapping signed-int64 comparison domain')
    return values, meta
