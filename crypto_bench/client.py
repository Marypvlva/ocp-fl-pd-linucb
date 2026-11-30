"""Client state machines; never receive another client's plaintext update.

verifl2022 follows commit -> publish masked aggregate -> signed consistency ->
open -> unmask, with signatures and seed commitments from ePrint 2022/1073.
lightverifl_layer implements authenticated one-shot coded group-mask recovery,
not the complete published LightVeriFL/SecAgg composition. See REPORT_RU.md.
"""
from hashlib import sha256
import secrets
import time

import numpy as np
from cryptography.hazmat.primitives.asymmetric import ed25519, x25519

from . import primitives as c


class Client:
    def __init__(self):
        self.signing = c.new_signing_key()
        self.stage = 'new'
        self.timings = {}

    def measure(self, key, function):
        start = time.perf_counter()
        result = function()
        self.timings[key] = self.timings.get(key, 0.)+time.perf_counter()-start
        return result

    def sign(self, kind, body):
        message = c.DOMAIN+self.context+kind.encode()+c.canonical(body)
        return dict(body=body, signature=self.signing.sign(message).hex())

    def verify(self, kind, envelope):
        body = envelope['body']
        i = body['id']
        if type(i) is not int or not 0 <= i < 4:
            raise ValueError('Invalid participant id')
        key = ed25519.Ed25519PublicKey.from_public_bytes(bytes.fromhex(self.identities[str(i)]))
        key.verify(bytes.fromhex(envelope['signature']), c.DOMAIN+self.context+kind.encode()+c.canonical(body))
        return body

    def require_stage(self, stage):
        if self.stage != stage:
            raise ValueError('Unexpected protocol stage: '+self.stage)

    def initialize(self, args, payload):
        self.require_stage('new')
        self.i = args['id']; self.d = args['dimension']; self.t = args['threshold']
        if type(self.i) is not int or not 0 <= self.i < 4 or not 1 <= self.d <= 100_000 or not 3 <= self.t <= 4:
            raise ValueError('This four-party suite requires t>=3; no weakened threshold')
        self.protocol = args['protocol']
        if self.protocol not in ('verifl2022', 'lightverifl_layer'):
            raise ValueError('Unsupported protocol')
        self.context = sha256(c.DOMAIN+c.canonical({k: args[k] for k in
            ('session', 'fixture_sha256', 'protocol', 'dimension', 'threshold')})).digest()
        if len(payload) != self.d*8:
            raise ValueError('Wrong local update size')
        self.vector = [int(v) % c.Q for v in np.frombuffer(payload, dtype='<i8')]
        self.generators = self.measure('generator_setup_s', lambda: c.bases(self.d))
        self.stage = 'initialized'
        return dict(id=self.i, signing_key=c.raw_public(self.signing.public_key()).hex()), b''

    def advertise(self, args, payload):
        self.require_stage('initialized')
        self.identities = args['identities']
        if set(self.identities) != {'0', '1', '2', '3'}:
            raise ValueError('A complete pinned four-party PKI is required')
        if self.identities[str(self.i)] != c.raw_public(self.signing.public_key()).hex():
            raise ValueError('Local signing identity replaced')
        self.channel_key = x25519.X25519PrivateKey.generate()
        self.mask_key = x25519.X25519PrivateKey.generate()
        body = dict(id=self.i, channel=c.raw_public(self.channel_key.public_key()).hex(),
                    mask=c.raw_public(self.mask_key.public_key()).hex())
        self.advert = self.sign('advert', body)
        self.stage = 'advertised'
        return self.advert, b''

    def share(self, args, payload):
        self.require_stage('advertised')
        ads = [self.verify('advert', envelope) for envelope in args['adverts']]
        if {a['id'] for a in ads} != {0, 1, 2, 3} or len(ads) != 4:
            raise ValueError('Missing/duplicate advertised key')
        self.ads = {a['id']: a for a in ads}
        boxes = {}
        if self.protocol == 'verifl2022':
            self.seed, self.seed_blind, self.key_blind = (secrets.token_bytes(32) for _ in range(3))
            secret_key = c.raw_private(self.mask_key)
            shares = c.share_bytes([self.seed, self.seed_blind, secret_key, self.key_blind], self.t)
            self.self_share = shares[self.i]
            body = dict(id=self.i, seed_commit=c.commit(self.context, 'seed', self.seed, self.seed_blind),
                        key_commit=c.commit(self.context, 'key', secret_key, self.key_blind))
            for j in range(4):
                if j != self.i:
                    aad = self.context+c.canonical([self.i, j, 'shamir'])
                    key = c.agree(self.channel_key, self.ads[j]['channel'], self.context)
                    boxes[str(j)] = c.seal(key, shares[j], aad)
        else:
            # Degree-(t-1) polynomial in the P-256 group. The constant mask is
            # recovered in one shot from t signed sums of evaluations.
            coefficients = [secrets.randbelow(c.Q-1)+1 for _ in range(self.t)]
            points = [a*c.G for a in coefficients]
            self.group_mask = points[0]
            self.self_share = None
            body = dict(id=self.i, coding='group-polynomial', threshold=self.t)
            for j in range(4):
                share = c.group_sum(pow(j+1, k, c.Q)*p for k, p in enumerate(points))
                value = c.point_encode(share)
                if j == self.i:
                    self.self_share = value
                else:
                    aad = self.context+c.canonical([self.i, j, 'coded-mask'])
                    key = c.agree(self.channel_key, self.ads[j]['channel'], self.context)
                    boxes[str(j)] = c.seal(key, value, aad)
        self.metadata = self.sign('metadata', body)
        self.stage = 'shared'
        return dict(metadata=self.metadata, boxes=boxes), b''

    def upload(self, args, payload):
        self.require_stage('shared')
        incoming = args['metadata']
        if set(incoming) != {'0', '1', '2', '3'}:
            raise ValueError('Metadata roster changed')
        self.metas = {}
        self.boxes = {}
        for index, item in incoming.items():
            j = int(index)
            body = self.verify('metadata', item['metadata'])
            if body['id'] != j:
                raise ValueError('Metadata identity mismatch')
            self.metas[j] = body
            if j != self.i:
                self.boxes[j] = item['box']
        if self.protocol == 'verifl2022':
            def mask():
                out = c.vector_sum([self.vector, c.prg(self.seed, self.d, self.context)], self.d)
                for j in range(4):
                    if j == self.i:
                        continue
                    pair_key = c.agree(self.mask_key, self.ads[j]['mask'], self.context)
                    values = c.prg(pair_key, self.d, self.context)
                    sign = 1 if self.i < j else -1
                    out = [(v+sign*m) % c.Q for v, m in zip(out, values)]
                return out
            vector = self.measure('mask_generation_s', mask)
            tag = self.measure('proof_generation_s', lambda: c.vector_hash(vector, self.generators))
        else:
            vector = list(self.vector)
            tag = self.measure('proof_generation_s', lambda: c.vector_hash(vector, self.generators))+self.group_mask
        self.input_tag = self.sign('input-tag', dict(id=self.i, tag=c.point_encode(tag)))
        self.stage = 'uploaded'
        return self.input_tag, c.vector_pack(vector)

    def publish(self, args, payload):
        self.require_stage('uploaded')
        tags = [self.verify('input-tag', item) for item in args['tags']]
        self.active = sorted(t['id'] for t in tags)
        if len(set(self.active)) != len(tags) or len(tags) < self.t or self.i not in self.active:
            raise ValueError('Insufficient or altered upload roster')
        if self.input_tag not in args['tags']:
            raise ValueError('Local upload tag replaced')
        self.tags = {t['id']: c.point_decode(t['tag']) for t in tags}
        self.published = c.vector_unpack(payload, self.d)
        self.sync_body = dict(tags=args['tags'], active=self.active,
                              masked_aggregate_sha256=sha256(payload).hexdigest(),
                              commits=[self.metas[j] for j in range(4)])
        self.stage = 'published'
        # id is outside the common transcript to permit independent signatures.
        return self.sign('sync', dict(id=self.i, transcript=self.sync_body)), b''

    def _decrypt(self, j):
        kind = 'shamir' if self.protocol == 'verifl2022' else 'coded-mask'
        key = c.agree(self.channel_key, self.ads[j]['channel'], self.context)
        return c.unseal(key, self.boxes[j], self.context+c.canonical([j, self.i, kind]))

    def opening(self, args, payload):
        self.require_stage('published')
        witnesses = [self.verify('sync', e) for e in args['syncs']]
        ids = [w['id'] for w in witnesses]
        if (len(set(ids)) != len(ids) or len(ids) < self.t or not set(ids) <= set(self.active) or
                any(w['transcript'] != self.sync_body for w in witnesses)):
            raise ValueError('Missing quorum or inconsistent aggregate transcript')
        if self.protocol == 'verifl2022':
            seeds, keys = {}, {}
            for j in range(4):
                share = self.self_share if j == self.i else self._decrypt(j)
                if j in self.active:
                    seeds[str(j)] = share[:2]
                else:
                    keys[str(j)] = share[2:]
            body = dict(id=self.i, own_seed=[self.seed.hex(), self.seed_blind.hex()],
                        seed_shares=seeds, key_shares=keys, active=self.active)
        else:
            total = c.group_sum(c.point_decode(self.self_share if j == self.i else self._decrypt(j))
                                for j in self.active)
            body = dict(id=self.i, encoded_sum=c.point_encode(total), active=self.active)
        self.stage = 'opened'
        return self.sign('opening', body), b''

    def finalize(self, args, payload):
        self.require_stage('opened')
        if self.protocol == 'verifl2022':
            if set(args['seeds']) != {str(j) for j in self.active} or set(args['keys']) != {str(j) for j in range(4) if j not in self.active}:
                raise ValueError('Opening roster mismatch')
            out = list(self.published)
            for j in self.active:
                seed, blind = [bytes.fromhex(v) for v in args['seeds'][str(j)]]
                if c.commit(self.context, 'seed', seed, blind) != self.metas[j]['seed_commit']:
                    raise ValueError('Invalid seed commitment opening')
                values = c.prg(seed, self.d, self.context)
                out = [(v-m) % c.Q for v, m in zip(out, values)]
            for index, opening in args['keys'].items():
                j = int(index)
                raw, blind = [bytes.fromhex(v) for v in opening]
                if c.commit(self.context, 'key', raw, blind) != self.metas[j]['key_commit']:
                    raise ValueError('Invalid mask-key commitment opening')
                private = x25519.X25519PrivateKey.from_private_bytes(raw)
                for k in self.active:
                    pair_key = c.agree(private, self.ads[k]['mask'], self.context)
                    values = c.prg(pair_key, self.d, self.context)
                    sign = 1 if k < j else -1
                    out = [(v-sign*m) % c.Q for v, m in zip(out, values)]
            self.timings['unmask_complete'] = True
            expected = c.group_sum(self.tags.values())
        else:
            openings = [self.verify('opening', e) for e in args['openings']]
            ids = [o['id'] for o in openings]
            if (len(set(ids)) != len(ids) or len(ids) < self.t or not set(ids) <= set(self.active) or
                    any(o['active'] != self.active for o in openings)):
                raise ValueError('Invalid coded-mask recovery quorum')
            chosen = sorted(openings, key=lambda o: o['id'])[:self.t]
            coefficients = c.lagrange_zero([o['id']+1 for o in chosen], c.Q)
            mask = c.group_sum(k*c.point_decode(o['encoded_sum']) for k, o in zip(coefficients, chosen))
            expected = c.group_sum(self.tags.values())+(c.Q-1)*mask
            out = list(self.published)
        actual = self.measure('proof_verification_s', lambda: c.vector_hash(self.published, self.generators))
        accepted = actual == expected
        self.stage = 'finished'
        return dict(id=self.i, accepted=accepted, output_sha256=sha256(c.vector_pack(out)).hexdigest(),
                    included_clients=self.active, timings=self.timings,
                    reason=None if accepted else 'aggregate_hash_mismatch'), b''

    def dispatch(self, operation, args, payload):
        if operation not in ('initialize', 'advertise', 'share', 'upload', 'publish', 'opening', 'finalize'):
            raise ValueError('Unknown client operation')
        return getattr(self, operation)(args, payload)
