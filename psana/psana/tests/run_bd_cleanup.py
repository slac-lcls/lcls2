"""MPI cleanup: every BD sees final transitions in both runs, including idle BDs."""

import sys
import time

from mpi4py import MPI

from psana import DataSource, utils
from psana.psexp import TransitionId


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    records = []
    # Reopen the same small run twice using the same DataSource communicators.
    ds = DataSource(exp="xpptut15", run=[14, 14], dir=sys.argv[1], batch_size=100)
    for run in ds.runs():
        final_services = []
        handle_transition = run._handle_transition

        def record_transition(dgrams):
            service = utils.first_service(dgrams)
            if service in (TransitionId.EndStep, TransitionId.EndRun):
                final_services.append(service)
            return handle_transition(dgrams)

        run._handle_transition = record_transition
        # Let A and then B finish before C/D first request a batch. This makes
        # the fast BD's follow-up compete with an unchecked BD's first request.
        if rank >= 2:
            time.sleep(0.2 * (rank - 2))
        count = sum(1 for _ in run.events())
        records.append((count, final_services))

    gathered = comm.allgather(records)
    assert all(len(rows) == 2 for rows in gathered), gathered
    for run_index in range(2):
        assert sum(rows[run_index][0] for rows in gathered) == 10, gathered
        for bd_rank, rows in enumerate(gathered[2:], start=2):
            assert rows[run_index][1] == [TransitionId.EndStep, TransitionId.EndRun], (
                bd_rank, run_index, rows)
    if rank == 0:
        print("BD_CLEANUP_OK", gathered, flush=True)


if __name__ == "__main__":
    main()
