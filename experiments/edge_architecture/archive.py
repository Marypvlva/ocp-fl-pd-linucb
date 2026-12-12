"""Preserve local signed evidence with a strict evidence-only file list."""

import argparse
from hashlib import sha256
from pathlib import Path
import tempfile
import zipfile

from experiments.edge_architecture.analyse import read
from experiments.edge_architecture.design import PLAN, blocks, plan
from experiments.edge_architecture.run import block_policies


def files(state, protocol, receipts):
    yield PLAN, 'plan.json'
    for name in ('freeze.json', 'probes.json', 'test.json', 'sensitivity.json', 'bench.json'):
        yield state/name, name
    for case in blocks(protocol):
        seed = case['seed']
        deck = f'decks/{seed}.json'
        yield state/deck, deck
        for method, _ in block_policies(protocol, case):
            path = state/'tcp'/f'{seed}_{method}'
            for file in ('summary.json', 'rounds.jsonl', 'budget.sqlite'):
                source = path/file
                yield source, source.relative_to(state).as_posix()
            if receipts:
                for source in sorted(path.glob('receipt_[0-9][0-9][0-9].npy')):
                    yield source, source.relative_to(state).as_posix()


def pack(state, output, receipts):
    protocol = plan()
    observed = read(state/'test.json')
    if len(observed['rows']) != protocol['sample_size']['total_tcp_episodes']:
        raise ValueError('The preregistered TCP panel must be complete')
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix='.partial', delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        manifest = []
        with zipfile.ZipFile(temp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=5) as archive:
            for path, target in files(state, protocol, receipts):
                data = path.read_bytes()
                archive.writestr(target, data)
                manifest.append(f'{sha256(data).hexdigest()}  {target}\n')
            archive.writestr('SHA256SUMS', ''.join(manifest))
        with zipfile.ZipFile(temp) as archive:
            for record in manifest:
                expected, target = record.strip().split('  ', 1)
                if sha256(archive.read(target)).hexdigest() != expected:
                    raise ValueError(f'Archived checksum does not match {target}')
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    return len(manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--include-receipts', action='store_true')
    args = parser.parse_args()
    count = pack(args.state, args.output, args.include_receipts)
    print('Archived and verified', count, 'files in', args.output, flush=True)


if __name__ == '__main__':
    main()
