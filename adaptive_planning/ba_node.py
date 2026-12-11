"""Opt-in BA role entry point; original service and authentication stay intact."""
import json
import re
import subprocess
import sys

from . import node
from . import ba_transport as transport
from .distributed_control import ControlClient,RemoteBudget


original_build=node.build


def build(spec):
    if spec.get('require_chrony'):
        text=subprocess.check_output(['chronyc','tracking'],text=True,timeout=5)
        offset=re.search(r'System time\s*:\s*([0-9.]+)',text)
        if not offset or float(offset.group(1))>.005 or not re.search(r'Leap status\s*:\s*Normal',text):
            raise ValueError('Remote clock is not synchronized within 5ms')
    server,key=original_build(spec)
    config=spec['ba_control'];transport.configure(spec['session'],'zlib1')
    client=ControlClient(url=config['url'],owner=config['owner'],key=config['keys'][config['owner']],
        ca=config['ca'],timeout=3.,pool_size=4,attempts=2)
    server.shaper=transport.FrameShaper(RemoteBudget(client),getattr(server.shaper,'guard',None))
    if config.get('submodel'):
        from .submodel import SubmodelRole
        server.service = SubmodelRole(spec['identity'], server.service)
    elif spec['role']=='worker':server.service=transport.CachedWorker(server.service)
    return server,key


def main():
    transport.install();transport.install_https();node.build=build
    node.serve(json.loads(sys.stdin.readline()))


if __name__=='__main__':main()
