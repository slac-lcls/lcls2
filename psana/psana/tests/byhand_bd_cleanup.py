"""Real MPI coverage for distinct-rank cleanup and repeated runs."""

import os
from pathlib import Path
import signal
import subprocess
import sys

import pytest

from setup_input_files import setup_input_files


@pytest.mark.parametrize("n_bds", [1, 2, 3, 4])
def test_bd_cleanup(tmp_path, n_bds):
    xtc_dir = setup_input_files(tmp_path)
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("PS_")}
    env.update(PS_PARALLEL="mpi", PS_EB_NODES="1", PS_SRV_NODES="0",
               PS_SMD_N_EVENTS="100", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    driver = Path(__file__).with_name("run_bd_cleanup.py")
    command = ["mpirun", "--oversubscribe", "-n", str(n_bds + 2),
               sys.executable, str(driver), str(xtc_dir)]
    with subprocess.Popen(command, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True,
                          start_new_session=True) as process:
        try:
            output, _ = process.communicate(timeout=90)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            output, _ = process.communicate()
            pytest.fail(f"MPI cleanup timed out with {n_bds} BDs:\n{output}")
        assert process.returncode == 0, output
    assert "BD_CLEANUP_OK" in output, output
