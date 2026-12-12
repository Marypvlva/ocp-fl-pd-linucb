"""Frozen block layout for the comparative architecture trial."""

import json
from pathlib import Path

from adaptive_planning.verified_tasks.decks import canonical_hash


PLAN = Path(__file__).with_name('plan.json')


def plan():
    return json.loads(PLAN.read_text())


def blocks(protocol, *, sensitivity=False):
    seed = protocol['sensitivity_seed'] if sensitivity else protocol['test_seed']
    for cell in protocol['cells']:
        count = protocol['sensitivity_per_cell'] if sensitivity else cell['main']
        offsets = sorted(range(count), key=lambda i: canonical_hash([340575, seed, i]))
        external = set(offsets[:cell['controls']]) if not sensitivity else set()
        for i in range(count):
            yield dict(seed=seed+i, budget=cell['budget'], mode=cell['mode'],
                       workers=protocol['workers'], controls=i in external)
        seed += count


def tcp_order(protocol):
    return sorted(blocks(protocol), key=lambda b: canonical_hash([92173, b]))
