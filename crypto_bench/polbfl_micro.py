"""Optional real author-circuit Groth16 benchmark, with no fallback results."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess

from .plans import save


AUTHOR_COMMIT = 'b6667a6dc73b942cd420c0afd6caeec941801604'


def run(author_root, manifest_path, input_path, directory, *, timeout=600):
    root=Path(author_root).resolve();directory=Path(directory).resolve()
    if directory.exists():raise ValueError('Use a fresh microbenchmark directory')
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()!=AUTHOR_COMMIT:
        raise ValueError('Author source commit differs from pinned PoL-BFL source')
    manifest=json.loads(Path(manifest_path).read_text())
    if manifest.get('upstream_commit')!=AUTHOR_COMMIT or manifest.get('classification')!='sampled_sgd_micro':
        raise ValueError('A separately classified, pinned author-circuit manifest is required')
    paths={}
    for name in ('wasm','zkey','vkey'):
        item=manifest['artifacts'][name];path=Path(item['path']).resolve()
        if sha256(path.read_bytes()).hexdigest()!=item['sha256']:
            raise ValueError('Groth16 artifact hash differs: '+name)
        paths[name]=str(path)
    values=json.loads(Path(input_path).read_text())
    if not values.get('sampleIndices'):
        raise ValueError('Missing sampled-SGD input; no dummy aggregation circuit accepted')
    directory.mkdir(parents=True)
    save(directory/'artifact_manifest.json',manifest)
    save(directory/'input.json',values)
    spec=dict(paths,author_root=str(root),input=str(directory/'input.json'),witness=str(directory/'witness.wtns'),
              proof=str(directory/'proof.json'),public=str(directory/'public.json'),result=str(directory/'result.json'))
    save(directory/'job.json',spec)
    env=dict(os.environ,NODE_OPTIONS='--max-old-space-size=1024',OMP_NUM_THREADS='1')
    with (directory/'stdout.log').open('w') as out,(directory/'stderr.log').open('w') as err:
        try:
            completed=subprocess.run(['node',str(Path(__file__).with_suffix('.cjs')),str(directory/'job.json')],
                stdout=out,stderr=err,env=env,timeout=timeout)
            if completed.returncode!=0:
                raise ValueError('Real Groth16 microbenchmark failed; inspect preserved logs')
        except Exception as exc:
            save(directory/'failure.json',dict(status='failed',type=type(exc).__name__,error=str(exc),
                 inferred_timings=None,full_protocol=False))
            raise
    return json.loads((directory/'result.json').read_text())
