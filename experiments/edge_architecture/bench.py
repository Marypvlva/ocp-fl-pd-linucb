"""Measure scheduler CPU and memory on matched queue snapshots after TCP stops."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path
import resource
import signal
from time import perf_counter_ns, process_time_ns
import tracemalloc

import numpy as np

from adaptive_planning.ba_experiment import dump
from adaptive_planning.edge_factorial.scenario import CAMPAIGN
from adaptive_planning.final_edge.study import models
from experiments.edge_architecture.design import plan
from experiments.edge_architecture.run import factory
from experiments.final_edge.scale import Deadline, interrupt, make_snapshot


def snapshot(args, *, memory):
    scheduler = make_snapshot(*args, builder=factory)
    if memory:
        tracemalloc.start()
    signal.setitimer(signal.ITIMER_REAL, .7 if memory else .4)
    wall, cpu = perf_counter_ns(), process_time_ns()
    complete = False
    try:
        scheduler.choose(1, args[0] % 3, (0, 1))
        complete = True
    except Deadline:
        pass
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        cpu = (process_time_ns()-cpu)/1e6
        wall = (perf_counter_ns()-wall)/1e6
        peak = tracemalloc.get_traced_memory()[1] if memory else None
        if memory:
            tracemalloc.stop()
    return complete, wall, cpu, peak


def process_measure(conn, args):
    with conn:
        signal.signal(signal.SIGALRM, interrupt)
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        ordinary = snapshot(args, memory=False)
        after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        traced = snapshot(args, memory=True)
        conn.send(dict(complete=ordinary[0], wall_ms=ordinary[1], cpu_ms=ordinary[2],
                       memory_complete=traced[0], python_peak_bytes=traced[3],
                       rss_peak_kib=after, rss_increment_kib=max(0, after-before)))


def isolated(context, args):
    reader, writer = context.Pipe(duplex=False)
    proc = context.Process(target=process_measure, args=(writer, args))
    proc.start()
    writer.close()
    with reader:
        if not reader.poll(15):
            proc.terminate()
            proc.join()
            raise TimeoutError('Scheduler benchmark process exceeded the outer safety timeout')
        try:
            row = reader.recv()
        except EOFError as exc:
            proc.join()
            raise RuntimeError(f'Scheduler benchmark exited {proc.exitcode}') from exc
    proc.join()
    if proc.exitcode != 0:
        raise RuntimeError(f'Scheduler benchmark exited {proc.exitcode}')
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True)
    args = parser.parse_args()
    protocol = plan()
    variants = dict(protocol['candidates'], **protocol['controls'])
    probes = json.loads((args.state/'probes.json').read_text())['rows']
    calibration, setup = models(probes, CAMPAIGN)
    # Pin a common native-import baseline outside the isolated snapshot timings.
    from ortools.sat.python import cp_model
    cp_model.CpSolver()
    context = mp.get_context('fork')
    rows = []
    for count in (2, 8, 16, 32):
        for seed in range(1003001, 1003009):
            b = (600000, 950000, 1850000)[seed % 3]
            methods = np.random.default_rng([count, seed]).permutation(list(variants))
            for method in methods:
                variant = variants[method]
                row = isolated(context, (seed, count, b, calibration, setup, method, variant))
                rows.append(dict(seed=seed, active=count, policy=method, budget=b, variant=variant, **row))
        dump(args.state/'bench.json', dict(rows=rows))
        print(count, len(rows), flush=True)


if __name__ == '__main__':
    main()
