"""Multi-run MPI reproducer: every rank must cross the run boundary intact.

Launch (S3DF, 16 ranks = smd0 + 3 EB + 12 BD):

    export PS_EB_NODES=3 PS_SRV_NODES=0
    mpirun -n 16 python byhand_multirun_boundary.py [exp run1 run2 ...]

Defaults to tmo101630127 runs 142 and 143 (8 smd streams, 28 steps each).
Counts events and steps per run with one DataSource per run, then with a
single DataSource over the run list, and asserts the two agree on every rank
total. Rank 0 prints MULTIRUN_OK with the multi-run wall time and event rate.
"""

import sys
import time

from mpi4py import MPI

import psana


def count(ds):
    seen = {}
    for run in ds.runs():
        n_steps = 0
        n_events = 0
        for step in run.steps():
            n_steps += 1
            for _ in step.events():
                n_events += 1
        seen[run.runnum] = (n_steps, n_events)
    return seen


def totals(comm, per_rank):
    gathered = comm.gather(per_rank, root=0)
    if comm.Get_rank() != 0:
        return None
    out = {}
    for seen in gathered:
        for runnum, (n_steps, n_events) in seen.items():
            steps, events = out.get(runnum, (0, 0))
            out[runnum] = (max(steps, n_steps), events + n_events)
    return out


def main():
    comm = MPI.COMM_WORLD
    exp = sys.argv[1] if len(sys.argv) > 1 else "tmo101630127"
    runs = [int(r) for r in sys.argv[2:]] or [142, 143]

    single = {}
    for runnum in runs:
        single.update(count(psana.DataSource(exp=exp, run=runnum)))
    ref = totals(comm, single)

    comm.Barrier()
    t0 = time.monotonic()
    multi = count(psana.DataSource(exp=exp, run=runs))
    comm.Barrier()
    elapsed = time.monotonic() - t0

    assert list(multi) == runs, f"rank {comm.Get_rank()} saw runs {list(multi)}"
    got = totals(comm, multi)
    if comm.Get_rank() == 0:
        assert got == ref, f"multi-run totals {got} != single-run totals {ref}"
        n_events = sum(events for _, events in got.values())
        print(f"MULTIRUN_OK runs={runs} totals={got} "
              f"elapsed={elapsed:.1f}s rate={n_events / elapsed:.0f} evt/s", flush=True)


if __name__ == "__main__":
    main()
