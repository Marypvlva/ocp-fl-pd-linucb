"""Action-independent controlled impairments applied to real TCP services.

Only the announced integer context is exposed before the profile decision.
The fault draw and schedule are evaluator-side data, logged after settlement.
Natural mode injects no impairments and cannot promise replay of the Internet.
"""
import copy
import math

import numpy as np


ROLES = tuple([f'w{i}' for i in range(4)]+[f'e{i}' for i in range(4)])
DEFAULT_NETWORK = dict(mode='natural', bandwidth_MBps=[0., 0.], delay_ms=[0., 0.],
                       client_bandwidth_factors=[1., 1., 1., 1.],
                       client_compute_delay_s=[0., 0., 0., 0.],
                       transient=dict(probability=0., duration_s=[0., 0.], roles=['w0', 'e0']),
                       outages=[], phases=[])


def finite_range(value, name, maximum=None):
    if (not isinstance(value, list) or len(value) != 2 or
            any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in value) or
            value[0] > value[1] or (maximum is not None and value[1] > maximum)):
        raise ValueError('Invalid '+name)


def validate_network(config, contexts):
    if set(config)-set(DEFAULT_NETWORK):
        raise ValueError('Unknown network field')
    net = copy.deepcopy(DEFAULT_NETWORK)
    net.update(copy.deepcopy(config))
    if net['mode'] not in ('natural', 'controlled'):
        raise ValueError('Unknown network mode')
    def impairment(row):
        finite_range(row['bandwidth_MBps'], 'bandwidth_MBps')
        if row['bandwidth_MBps'][0] == 0 and row['bandwidth_MBps'][1] != 0:
            raise ValueError('Zero bandwidth means uncapped; do not mix it with positive caps')
        finite_range(row['delay_ms'], 'delay_ms', 1000)
        for key in ('client_bandwidth_factors', 'client_compute_delay_s'):
            vals = row[key]
            if (not isinstance(vals, list) or len(vals) != 4 or
                    any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in vals)):
                raise ValueError('Invalid '+key)
        if min(row['client_bandwidth_factors']) <= 0 or max(row['client_compute_delay_s']) > 5:
            raise ValueError('Invalid controlled client heterogeneity')
        transient = row['transient']
        if set(transient) != {'probability', 'duration_s', 'roles'}:
            raise ValueError('Invalid transient fields')
        if not 0 <= transient['probability'] <= 1:
            raise ValueError('Invalid transient probability')
        finite_range(transient['duration_s'], 'transient duration', 5)
        if len(set(transient['roles']))!=len(transient['roles']) or not set(transient['roles']) <= set(ROLES):
            raise ValueError('Unknown transient role')
    impairment(net)
    starts = set()
    for phase in net['phases']:
        if set(phase)-set(DEFAULT_NETWORK)-{'start', 'context'} or set(phase) & {'mode', 'outages', 'phases'}:
            raise ValueError('Invalid phase fields')
        if type(phase.get('start')) is not int or phase['start'] < 1 or phase['start'] in starts:
            raise ValueError('Distinct positive phase start rounds required')
        if type(phase.get('context')) is not int or not 0 <= phase['context'] < contexts:
            raise ValueError('Phase context outside public context catalog')
        starts.add(phase['start'])
        row = dict(net, **{k: v for k, v in phase.items() if k not in ('start', 'context')})
        impairment(row)
    net['phases'].sort(key=lambda p: p['start'])
    for outage in net['outages']:
        if (set(outage) != {'start', 'stop', 'roles'} or
                type(outage['start']) is not int or type(outage['stop']) is not int or
                not 1 <= outage['start'] <= outage['stop'] or not set(outage['roles']) <= set(ROLES)):
            raise ValueError('Invalid prolonged outage (inclusive round interval)')
    if net['mode'] == 'natural':
        if (net['bandwidth_MBps'] != [0., 0.] or net['delay_ms'] != [0., 0.] or
                net['transient']['probability'] or net['outages'] or
                net['client_bandwidth_factors'] != [1., 1., 1., 1.] or
                net['client_compute_delay_s'] != [0., 0., 0., 0.] or net['phases']):
            raise ValueError('Injected conditions require controlled network mode')
    return net


def round_environment(network, seed, t):
    row = copy.deepcopy(network)
    context = 0
    for phase in network['phases']:
        if phase['start'] <= t:
            context = phase['context']
            row.update({k: v for k, v in phase.items() if k not in ('start', 'context')})
    rng = np.random.default_rng(np.random.SeedSequence([seed, t, 271193]))
    rate = float(rng.uniform(*row['bandwidth_MBps']))
    delay = float(rng.uniform(*row['delay_ms']))
    silence = {r: 0. for r in ROLES}
    for role in row['transient']['roles']:
        if rng.random() < row['transient']['probability']:
            silence[role] = float(rng.uniform(*row['transient']['duration_s']))
    down = sorted({role for outage in row['outages'] if outage['start'] <= t <= outage['stop']
                   for role in outage['roles']})
    return context, dict(network_mode=row['mode'], rate_MBps=rate, delay_ms=delay,
                         client_bandwidth_factors=row['client_bandwidth_factors'],
                         client_compute_delay_s=row['client_compute_delay_s'],
                         silence_s=silence, down_roles=down)


def apply_environment(cluster, shaper, world, *, submodel_task=None):
    rate, delay = world['rate_MBps'], world['delay_ms']
    factors = dict(zip((f'w{i}' for i in range(4)), world['client_bandwidth_factors']))
    shaper.configure(dict(rates={'*': rate, **{r: rate*f for r, f in factors.items()}}, delay_ms=delay))
    specs = {r: dict(shape=dict(rates={'*': rate*factors.get(r, 1.)}, delay_ms=delay),
                     silent_for=0. if r in world['down_roles'] else world['silence_s'][r],
                     compute_delay_s=world['client_compute_delay_s'][int(r[1:])] if r.startswith('w') else 0.)
             for r in cluster.peers}
    if submodel_task is not None:
        for spec in specs.values():
            spec['submodel_task'] = submodel_task
    cluster.configure_roles(specs)
    if world['down_roles']:
        cluster.gates({r: 'silent' for r in world['down_roles']})
