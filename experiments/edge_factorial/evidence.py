"""Pack only public-deck and verified episode evidence from the completed trial."""

import argparse
from hashlib import sha256
from pathlib import Path
import zipfile

from experiments.edge_factorial.analyse import audit, read
from experiments.edge_factorial.run import PLAN


def evidence_paths(state, rows, probes, *, include_receipts):
    for name in ('selection.json', 'probes.json', 'tuning.json', 'replay_test.json', 'scale.json'):
        path = state/name
        if path.exists():
            yield path
    for seed in sorted({r['seed'] for r in rows+probes}):
        yield state/'decks'/f'{seed}.json'
    for mode, series in (
        ('probes', [str(seed) for seed in sorted({r['seed'] for r in probes})]),
        ('tcp', [f"{r['seed']}_{r['policy']}" for r in rows]),
    ):
        for name in series:
            path = state/mode/name
            yield path/'budget.sqlite'
            yield path/'rounds.jsonl'
            yield path/('summary.json' if mode == 'tcp' else 'measured.json')
            if include_receipts:
                yield from sorted(path.glob('receipt_[0-9][0-9][0-9].npy'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--include-receipts', action='store_true')
    args = parser.parse_args()
    state = args.state
    plan, frozen = read(PLAN), read(state/'selection.json')
    probes = read(state/'probes.json')['rows']
    rows, _ = audit(state, plan, frozen, probes)
    members = list(evidence_paths(state, rows, probes, include_receipts=args.include_receipts))
    temporary = args.archive.with_suffix('.tmp')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=5) as archive:
        archive.write(PLAN, 'plan.json')
        manifest = [f'{sha256(PLAN.read_bytes()).hexdigest()}  plan.json']
        for path in members:
            relative = path.relative_to(state).as_posix()
            archive.write(path, relative)
            manifest.append(f'{sha256(path.read_bytes()).hexdigest()}  {relative}')
        archive.writestr('SHA256SUMS', '\n'.join(manifest)+'\n')
    temporary.replace(args.archive)
    with zipfile.ZipFile(args.archive) as archive:
        failure = archive.testzip()
        if failure is not None:
            raise ValueError(f'Corrupt member {failure}')
    print(f'{args.archive} {args.archive.stat().st_size} bytes, {len(members)} evidence files')


if __name__ == '__main__':
    main()
