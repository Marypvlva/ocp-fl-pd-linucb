"""Separate protocol benchmark CLI. No host connection occurs on import/plan."""
import argparse
import json
from pathlib import Path

from . import fixtures, plans
from .runner import PROTOCOLS, SCENARIOS


def read(path):
    return json.loads(Path(path).read_text()) if path else None


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('sources');sub.add_parser('artifact-check')
    q=sub.add_parser('fixture');q.add_argument('--out',type=Path,required=True)
    q.add_argument('--kind',choices=['ocp-gradient','synthetic'],default='ocp-gradient')
    q.add_argument('--dimension',type=int,default=38410);q.add_argument('--seed',type=int,default=20261130)
    q.add_argument('--partition',choices=['iid','non_iid'],default='iid')
    q=sub.add_parser('plan');q.add_argument('--out',type=Path,required=True);q.add_argument('--fixture',type=Path,required=True)
    q.add_argument('--protocols',nargs='+',choices=PROTOCOLS,default=list(PROTOCOLS))
    q.add_argument('--scenarios',nargs='+',choices=SCENARIOS,default=['honest'])
    q.add_argument('--repeats',type=int,default=1);q.add_argument('--threshold',type=int,choices=[3,4],default=3)
    q.add_argument('--network-json',type=Path);q.add_argument('--placement',type=Path)
    for cmd in ('verify','run','progress','stop','audit','export'):
        q=sub.add_parser(cmd);q.add_argument('--out',type=Path,required=True)
        if cmd=='run':q.add_argument('--resume',action='store_true');q.add_argument('--queue-drained',action='store_true')
        if cmd=='export':q.add_argument('--dest',type=Path,required=True)
    q=sub.add_parser('polbfl-micro');q.add_argument('--author-root',type=Path,required=True)
    q.add_argument('--artifacts',type=Path,required=True);q.add_argument('--input',type=Path,required=True)
    q.add_argument('--out',type=Path,required=True);q.add_argument('--timeout',type=float,default=600.)
    args=p.parse_args(argv)
    if args.command=='sources':
        result=read(Path(__file__).with_name('upstream.lock.json'))
    elif args.command=='artifact-check':
        from .artifact_checks import known_relation_hash_fixture
        result=known_relation_hash_fixture()
    elif args.command=='fixture':
        result=fixtures.create(args.out,seed=args.seed,kind=args.kind,dimension=args.dimension,partition=args.partition)
    elif args.command=='plan':
        result=plans.create(args.out,args.fixture,protocols=args.protocols,scenarios=args.scenarios,repeats=args.repeats,
                            threshold=args.threshold,network=read(args.network_json),placement=read(args.placement))
    elif args.command=='verify':
        result=plans.verify(args.out);result=dict(verified=True,cases=len(result['jobs']))
    elif args.command=='run':
        result=plans.run(args.out,resume=args.resume,queue_drained=args.queue_drained)
    elif args.command=='progress':
        result=plans.progress(args.out)
    elif args.command=='stop':
        plans.verify(args.out);(args.out/'STOP').touch();result=dict(stop='after current complete case')
    elif args.command=='audit':
        result=plans.audit(args.out)
    elif args.command=='export':
        result=plans.export(args.out,args.dest)
    elif args.command=='polbfl-micro':
        from .polbfl_micro import run
        result=run(args.author_root,args.artifacts,args.input,args.out,timeout=args.timeout)
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    return 0
