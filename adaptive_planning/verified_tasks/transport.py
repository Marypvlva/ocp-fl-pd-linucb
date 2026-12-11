"""Use live TCP, the existing projection verifier and a paced byte ledger."""

from contextlib import contextmanager
from hashlib import sha256
import secrets
import time

import numpy as np

from .. import ba_transport, submodel
from ..ba_experiment import expected_update, sources, tls_material
from ..distributed import load_placement
from ..distributed_control import ControlClient, ControlServer, Ledger, RemoteBudget
from ..experiment_kit.environment import apply_environment
from ..ridge_statistics import make_task


PROFILE = dict(deadline=1.8, compute_window=.50, aggregate_window=.47, resume_window=.16,
               retry_compute=True, retry_edge=True)
ROLES = ('coordinator', *(f'w{i}' for i in range(4)), *(f'e{i}' for i in range(4)))


class PacedLedger(Ledger):
    """The persistent limit is the episode ceiling; each round releases a prefix."""

    def __init__(self, path, limit):
        super().__init__(path, limit)
        self.episode_limit = limit

    def release(self, cap):
        with self.lock:
            state = self.apply('coordinator', 'state', {})
            if not state['spent'] <= cap <= self.episode_limit or state['reserved']:
                raise ValueError('Invalid paced prefix or unsettled receipt')
            self.limit = cap
            return state


@contextmanager
def live(directory, authority, catalogue, budget, state, *, management_timeout=10.):
    if (directory/'budget.sqlite').exists():
        raise ValueError(f'Preserve clustered evidence at {directory}')
    directory.mkdir(parents=True, exist_ok=True)
    tls = state/'private_tls'
    tls_material(tls)
    ledger = PacedLedger(directory/'budget.sqlite', budget)
    keys = {role: secrets.token_bytes(32) for role in ROLES}
    service = ControlServer(('127.0.0.1', 0), ledger, keys, lambda _: {},
                            str(tls/'tls.crt'), str(tls/'tls.key'), max_workers=32).start()
    url = f'https://127.0.0.1:{service.http.server_port}'
    ca = str(tls/'tls.crt')
    spec = dict(url=url, ca=ca, keys={r: k.hex() for r, k in keys.items()}, source_hashes=sources(), submodel=True)
    cluster = ba_transport.BACluster(catalogue.packed, hidden=384, rpc_timeout=3., selection_authority=authority,
                                     placement=load_placement('local', 4), physical_faults=False,
                                     ba_control=spec, startup_timeout=120, control_timeout=management_timeout)
    client = ControlClient(url=url, owner='coordinator', key=keys['coordinator'].hex(),
                           ca=ca, timeout=3., pool_size=4, attempts=2)
    try:
        with cluster:
            shaper = ba_transport.FrameShaper(RemoteBudget(client))
            cluster.shaper = shaper
            cluster.profile = PROFILE
            ba_transport.configure(cluster.session, 'zlib1')
            yield Bench(ledger, cluster, shaper, catalogue, authority)
    finally:
        client.close()
        service.close()
        ledger.close()


class Bench:
    def __init__(self, ledger, cluster, shaper, catalogue, authority):
        self.ledger, self.cluster, self.shaper = ledger, cluster, shaper
        self.catalogue, self.authority = catalogue, authority

    def skip(self, slot, cap):
        self.ledger.release(cap)
        self.cluster.round_id = slot

    def attempt(self, slot, job, width, world, cap, directory):
        started = time.monotonic()
        before = self.ledger.release(cap)
        ticket = self.authority.tickets[slot-1]
        model = self.catalogue.model(job, width)
        groups = self.catalogue.groups[job]
        task = make_task(ticket, self.catalogue.configuration(job, width), model,
                         partition=self.catalogue.parts[job])
        scope = submodel.proof_session(self.cluster.session, task)
        apply_environment(self.cluster, self.shaper, world, submodel_task=task)
        self.cluster.groups = groups
        self.cluster.dimension = model.nparam
        result = self.cluster.run_round(model, 'F+P', selection=ticket, proof_session=scope,
                                        deadline_s=PROFILE['deadline'])
        interrupted = {r: 'up' for r, duration in world['silence_s'].items() if duration > 0.}
        interrupted.update(dict.fromkeys(world['down_roles'], 'up'))
        if interrupted:
            self.cluster.gates(interrupted)
        stop = time.monotonic()+7.
        state = self.ledger.apply('coordinator', 'state', {})
        while state['reserved'] and time.monotonic() < stop:
            time.sleep(.01)
            state = self.ledger.apply('coordinator', 'state', {})
        if state['reserved']:
            raise ValueError('TCP experiment ended a round with frames in flight')
        count = state['spent'] - before['spent']
        meters = self.cluster.collect_metrics(slot)
        if meters['app_tx_bytes'] != count or state['spent'] > cap:
            raise ValueError('Byte ledger and transport meters disagree')
        digest = None
        if result.accepted:
            exact = expected_update(model, groups, ticket['selected'])
            np.testing.assert_array_equal(result.vector, exact)
            digest = sha256(exact.astype('<i8').tobytes()).hexdigest()
            if directory is not None:
                np.save(directory/f'receipt_{slot:03}.npy', result.vector, allow_pickle=False)
        evidence = dict(accepted=bool(result.accepted), bytes=count,
                        censored=state['denied_frames'] > before['denied_frames'],
                        task=task, proof_session=scope.hex(), wire_session=self.cluster.session,
                        digest=digest, elapsed_s=time.monotonic()-started,
                        errors=result.errors)
        return evidence, (result.vector if result.accepted else None)
