"""Executable checks of inspected upstream setup assumptions, not a full run."""
from .primitives import G, point_encode


def known_relation_hash_fixture():
    # Upstream EC.py distinct_point_compute(alpha) publishes g_j=alpha_j*G.
    # Moving x by (alpha_1,-alpha_0) leaves its group hash unchanged.
    alpha = [1, 2]
    original, changed = [3, 4], [5, 3]
    left = sum(a*x for a, x in zip(alpha, original))*G
    right = sum(a*x for a, x in zip(alpha, changed))*G
    return dict(scope='real P-256 mechanism test of the inspected public-alpha setup; upstream MPI not executed',
                source='https://github.com/bbuyukates/LightVeriFL-fast/blob/b4e2ca61a38adf94479afb07268290bfd17b6e0a/ServerVerification/utils/EC.py',
                alpha=alpha, original=original, changed=changed,
                equal_hash=left == right, original_hash=point_encode(left), changed_hash=point_encode(right))
