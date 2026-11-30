"""Real P-256 group hashing, X25519, Ed25519, AES-GCM and Shamir sharing.

Public vector generators use domain-separated hash-to-x / try-and-increment,
with cofactor-one P-256 validation. Their discrete-log relations are not
published. This is an experimental setup, not a claim of RFC 9380 conformance.
"""
from hashlib import sha256, shake_256
import json
import secrets
import struct

from Crypto.PublicKey import ECC
from cryptography.hazmat.primitives.asymmetric import ed25519, x25519
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes, serialization


CURVE = 'P-256'
Q = int(ECC._curves[CURVE].order)
P = int(ECC._curves[CURVE].p)
G = ECC.construct(curve=CURVE, d=1).pointQ
SS_PRIME = 2**521-1
DOMAIN = b'OCP-CRYPTO-BENCH/v1/'


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True,
                      allow_nan=False).encode()


def raw_private(key):
    return key.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                             serialization.NoEncryption())


def raw_public(key):
    return key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def point_encode(point):
    if point.is_point_at_infinity():
        return '00'
    return (bytes([2+(int(point.y) & 1)])+int(point.x).to_bytes(32, 'big')).hex()


def point_decode(encoded):
    data = bytes.fromhex(encoded)
    if data == b'\0':
        return 0*G
    if len(data) != 33 or data[0] not in (2, 3):
        raise ValueError('Invalid compressed P-256 point')
    x = int.from_bytes(data[1:], 'big')
    if x >= P:
        raise ValueError('Noncanonical curve coordinate')
    yy = (pow(x, 3, P)-3*x+int(ECC._curves[CURVE].b)) % P
    y = pow(yy, (P+1)//4, P)
    if y*y % P != yy:
        raise ValueError('Point not on P-256')
    if y & 1 != data[0] & 1:
        y = P-y
    return ECC.EccPoint(x, y, curve=CURVE)


def generator(index):
    for counter in range(2**32):
        digest = sha256(DOMAIN+b'generator/'+struct.pack('>II', index, counter)).digest()
        x = int.from_bytes(digest, 'big')
        if x >= P:
            continue
        rhs = (pow(x, 3, P)-3*x+int(ECC._curves[CURVE].b)) % P
        y = pow(rhs, (P+1)//4, P)
        if y*y % P == rhs:
            if y & 1 != digest[0] & 1:
                y = P-y
            return ECC.EccPoint(x, y, curve=CURVE)
    raise RuntimeError('Hash-to-curve counter exhausted')


def bases(dimension):
    return [generator(j) for j in range(dimension)]


def group_sum(points):
    result = 0*G
    for point in points:
        result += point
    return result


def vector_hash(vector, generators):
    if len(vector) != len(generators):
        raise ValueError('Hash dimension mismatch')
    return group_sum((int(x) % Q)*g for x, g in zip(vector, generators))


def vector_pack(vector):
    return b''.join((int(x) % Q).to_bytes(32, 'big') for x in vector)


def vector_unpack(data, dimension):
    if len(data) != dimension*32:
        raise ValueError('Wrong field-vector length')
    values = [int.from_bytes(data[j:j+32], 'big') for j in range(0, len(data), 32)]
    if any(v >= Q for v in values):
        raise ValueError('Noncanonical field scalar')
    return values


def vector_sum(vectors, dimension):
    result = [0]*dimension
    for vector in vectors:
        if len(vector) != dimension:
            raise ValueError('Vector dimension mismatch')
        result = [(a+int(b)) % Q for a, b in zip(result, vector)]
    return result


def signed_values(vector):
    return [v if v <= Q//2 else v-Q for v in vector]


def prg(seed, dimension, context):
    # 384-bit reduction to a 256-bit field: reduction bias < 2^-128.
    data = shake_256(DOMAIN+b'mask/'+context+seed).digest(48*dimension)
    return [int.from_bytes(data[j:j+48], 'big') % Q for j in range(0, len(data), 48)]


def commit(context, kind, message, randomness):
    return sha256(DOMAIN+b'commit/'+context+kind.encode()+
                  len(message).to_bytes(4, 'big')+message+randomness).hexdigest()


def agree(private, public_hex, context):
    peer = x25519.X25519PublicKey.from_public_bytes(bytes.fromhex(public_hex))
    shared = private.exchange(peer)
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=context,
                info=DOMAIN+b'pair-key').derive(shared)


def seal(key, value, aad):
    nonce = secrets.token_bytes(12)
    return (nonce+AESGCM(key).encrypt(nonce, canonical(value), aad)).hex()


def unseal(key, value, aad):
    data = bytes.fromhex(value)
    if len(data) < 28:
        raise ValueError('Truncated encrypted share')
    return json.loads(AESGCM(key).decrypt(data[:12], data[12:], aad))


def share_bytes(values, threshold, population=4):
    """Independent Shamir polynomials over a field that holds any 32-byte seed."""
    result = {i: [] for i in range(population)}
    for value in values:
        if len(value) > 32:
            raise ValueError('Seed too long')
        coefficients = [int.from_bytes(value, 'big')]+[secrets.randbelow(SS_PRIME) for _ in range(threshold-1)]
        for i in result:
            x = i+1
            result[i].append(str(sum(c*pow(x, j, SS_PRIME) for j, c in enumerate(coefficients)) % SS_PRIME))
    return result


def lagrange_zero(indices, modulus):
    if len(set(indices)) != len(indices) or not indices:
        raise ValueError('Distinct nonempty interpolation indices required')
    answer = []
    for x in indices:
        numerator = denominator = 1
        for y in indices:
            if y != x:
                numerator = numerator*(-y) % modulus
                denominator = denominator*(x-y) % modulus
        answer.append(numerator*pow(denominator, -1, modulus) % modulus)
    return answer


def combine_bytes(shares, threshold, widths):
    if len(shares) < threshold or len({i for i, _ in shares}) != len(shares):
        raise ValueError('Insufficient or duplicate secret shares')
    chosen = shares[:threshold]
    coeff = lagrange_zero([i+1 for i, _ in chosen], SS_PRIME)
    result = []
    for j, width in enumerate(widths):
        terms = [int(row[j]) for _, row in chosen]
        if any(not 0 <= value < SS_PRIME for value in terms):
            raise ValueError('Invalid secret share')
        value = sum(c*v for c, v in zip(coeff, terms)) % SS_PRIME
        if value >= 256**width:
            raise ValueError('Reconstructed seed outside its domain')
        result.append(value.to_bytes(width, 'big'))
    return result


def new_signing_key():
    return ed25519.Ed25519PrivateKey.generate()
