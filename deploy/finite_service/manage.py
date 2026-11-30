"""Incremental update/readiness using existing Timeweb keys and TLS.

Network actions run only through explicit update-workers/check commands. No
initialization, key generation, full redeployment or historical data migration.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from adaptive_planning.experiment_kit.cli import readiness  # noqa: E402
from adaptive_planning.experiment_kit.plans import save  # noqa: E402

TAG = 'v0.10.0-rc.1'
COORDINATOR = '77.233.212.217'
WORKERS = ('194.87.130.82', '5.129.237.53')
STATE = ROOT/'deploy/ba_pd/state'


def ssh_options():
    options = ['-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=10']
    key = ROOT/'deploy/timeweb/state/coordinator_key'
    if key.exists():
        options[:0] = ['-i', str(key)]
    return options


def remote(host, command):
    if host not in WORKERS:
        raise ValueError('Host outside the existing two workers')
    return subprocess.check_output(['ssh', *ssh_options(), 'root@'+host, command], text=True)


def update_workers():
    # git switch refuses conflicting tracked files; no reset/clean/stash/force.
    command = (f'cd {shlex.quote(str(ROOT))} && '
               'git diff --quiet && git diff --cached --quiet && '
               f'git fetch origin tag {TAG} && git switch --detach {TAG} && '
               '.venv/bin/python -m pip install --no-deps --no-build-isolation -e . && '
               'git rev-parse HEAD')
    for host in WORKERS:
        print(host, remote(host, command), flush=True)


def check():
    path = STATE/'placement.json'
    if not path.exists():
        raise ValueError('Missing existing deploy/ba_pd/state/placement.json; recover it from the v0.9.0 stand backup')
    place = json.loads(path.read_text())
    control = place['control']
    cert = Path(control['tls_dir'])/'tls.crt'
    key = Path(control['tls_dir'])/'tls.key'
    if not key.is_file() or not cert.is_file():
        raise ValueError('Existing coordinator TLS material missing; no automatic replacement')
    subprocess.run(['openssl', 'x509', '-in', str(cert), '-noout', '-checkend', '3600'], check=True, capture_output=True)
    script = ('from adaptive_planning.experiment_kit.cli import readiness; '
              'from hashlib import sha256; from pathlib import Path; import json,subprocess; '
              f'p=Path({control["remote_ca"]!r}); '
              'subprocess.run(["openssl","x509","-in",str(p),"-noout","-checkend","3600"],check=True,capture_output=True); '
              'r=readiness(True); r["tls_ca_sha256"]=sha256(p.read_bytes()).hexdigest(); print(json.dumps(r))')
    command = f'cd {shlex.quote(str(ROOT))} && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -c {shlex.quote(script)}'
    reports = {host: json.loads(remote(host, command)) for host in WORKERS}
    reports[COORDINATOR] = dict(readiness(True), tls_ca_sha256=sha256(cert.read_bytes()).hexdigest())
    if len({r['source_digest'] for r in reports.values()}) != 1:
        raise ValueError('Coordinator/worker source hashes differ')
    if len({json.dumps(r['runtime_versions'],sort_keys=True) for r in reports.values()})!=1:
        raise ValueError('Coordinator/worker Python or dependency versions differ')
    if len({r['tls_ca_sha256'] for r in reports.values()}) != 1:
        raise ValueError('Existing pinned TLS certificates differ')
    if any(r['free_disk_bytes'] < 512*1024**2 for r in reports.values()):
        raise ValueError('Less than 512 MiB free for durable logs')
    save(STATE/'health_v010.json', reports)
    return reports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['update-workers', 'check'])
    args = p.parse_args()
    if args.command == 'update-workers':
        update_workers()
    else:
        print(json.dumps(check(), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
