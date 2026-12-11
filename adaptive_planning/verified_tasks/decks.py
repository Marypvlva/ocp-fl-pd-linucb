"""Generate and validate the canonical OCP tickets shared by paired runs."""

from hashlib import sha256
import json
from pathlib import Path

from ..ba_experiment import GENESIS, ceremony, dump
from ..ocp_chain import OcpChain, verify_certificate
from ..ocp_randomness import BeaconSpec


HORIZON = 144


def canonical_hash(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def generate(directory, seed, *, horizon=HORIZON):
    if not 1 <= horizon <= HORIZON:
        raise ValueError('Certificate deck horizon outside the supported range')
    path = Path(directory)/f'{seed}.json'
    if path.exists():
        return seed
    chain = OcpChain.local(4, 2, genesis_timestamp=GENESIS)
    tickets = []
    for slot in range(1, horizon+1):
        tickets.append(ceremony(chain, seed, slot))
        if slot % 36 == 0:
            print(f'OCP {seed} {slot}/{horizon}', flush=True)
    anchor = chain.export()
    dump(path, dict(seed=seed, tickets=tickets, tickets_sha256=canonical_hash(tickets), chain=anchor))
    return seed


class DeckAuthority:
    """Use a pinned canonical snapshot from the original EVM ceremony.

    The scheduler receives only the current roster. The runner verifies the
    commitment openings, beacon, selection and pinned finalization of each
    ticket separately from the scheduling policy.
    """

    def __init__(self, path, *, horizon=HORIZON):
        if not 1 <= horizon <= HORIZON:
            raise ValueError('Certificate deck horizon outside the supported range')
        deck = json.loads(path.read_text())
        anchor = deck['chain']
        self.tickets = deck['tickets']
        self.digest = canonical_hash(self.tickets)
        if self.digest != deck['tickets_sha256'] or len(self.tickets) != horizon:
            raise ValueError('Certificate deck digest or length differs')
        spec = BeaconSpec(**anchor['beacon_spec'])
        finals = {r['block_number']: r['block_hash'] for r in anchor['receipts'] if r['operation'] == 'finalize'}
        if len(finals) != horizon:
            raise ValueError('Expected a unique canonical finalization for every slot')
        self.rosters = []
        for i, ticket in enumerate(self.tickets, 1):
            if (ticket['round'] != i or ticket['chain_id'] != anchor['chain_id']
                    or ticket['contract'] != anchor['contract'] or len(ticket['clients']) != 4
                    or ticket['sample_size'] != 2 or finals.get(ticket['block_number']) != ticket['block_hash']):
                raise ValueError('Ticket does not match the pinned EVM claim')
            self.rosters.append(verify_certificate(ticket, spec))

    def authorize(self, ticket, round_id, workers):
        if workers != 4 or not 1 <= round_id <= len(self.tickets) or ticket != self.tickets[round_id-1]:
            raise ValueError('Uncertified OCP ticket for this execution slot')
        return self.rosters[round_id-1]
