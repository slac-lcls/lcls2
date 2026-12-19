"""restart must not let a new job start while the old one is still exiting.

After scancel, Slurm gives a step up to KillWait (30 s on the DAQ nodes) to exit, and
the job stays in squeue (COMPLETING) until it has.  restart used to skip both stop()'s
wait and start()'s "still running" check, so the new job could open the same device
(e.g. a KCU's /dev/datadev_N, resetting its timing link) while the old process still
had it open.
"""

import types

import pytest


def make_runner(main_mod):
    runner = object.__new__(main_mod.Runner)
    runner.config = {"epix100_1_0": {"cmd": "drp"}}
    runner.sbjob = {"drp-srcf-cmp044": {"epix100_1_0": {"cmd": "drp"}}}
    runner.node_features = None
    return runner


class FakeSbman:
    """Job table keyed by comment, shared between squeue lookups and scancel."""

    as_step = False

    def __init__(self, jobs):
        self.jobs = jobs  # comment -> {"job_id", "job_name", "state"}

    def get_job_info(self, strict=False):
        return dict(self.jobs)

    def get_comment(self, config_id):
        return f"x0_p0_s0_{config_id}"

    def generate(self, *args, **kwargs):
        pass


def install_slurm(monkeypatch, main_mod, sbman, polls_until_gone):
    """Fake scancel/squeue: cancelled jobs stay COMPLETING for N squeue polls."""
    state = {"polls": 0, "cancelled": set()}

    def fake_run_slurm(cmd, *args, **kwargs):
        if cmd == "scancel":
            state["cancelled"].update(args)
            return types.SimpleNamespace(returncode=0, stdout="")
        if cmd == "squeue":
            state["polls"] += 1
            if state["polls"] > polls_until_gone:
                sbman.jobs.clear()
                return types.SimpleNamespace(returncode=0, stdout="")
            lines = [f"{j['job_id']}|COMPLETING" for j in sbman.jobs.values()]
            return types.SimpleNamespace(returncode=0, stdout="\n".join(lines))
        raise AssertionError(f"unexpected slurm command {cmd}")

    monkeypatch.setattr(main_mod, "run_slurm", fake_run_slurm)
    monkeypatch.setattr(main_mod.time, "sleep", lambda s: None)
    return state


def test_restart_waits_for_old_job_before_submitting(monkeypatch):
    pytest.importorskip("typer")
    import psalg.slurm.main as main_mod

    sbman = FakeSbman(
        {"x0_p0_s0_epix100_1_0": {"job_id": 111, "job_name": "epix100_1_0"}}
    )
    runner = make_runner(main_mod)
    runner.sbman = sbman
    runner.get_unique_prefix = lambda: "x0_p0_s0"
    state = install_slurm(monkeypatch, main_mod, sbman, polls_until_gone=3)

    submitted = []

    def fake_submit(verbose=False):
        # The old job must already be gone from squeue when the new one is submitted.
        assert sbman.jobs == {}, "submitted while the old job was still in squeue"
        submitted.append(True)
        return 0

    runner.submit = fake_submit

    runner.restart(unique_ids="epix100_1_0")

    assert state["cancelled"] == {"111"}
    assert state["polls"] == 4  # 3 COMPLETING polls, then gone
    assert submitted == [True]


def test_stop_raises_naming_the_jobs_that_outlive_the_wait(monkeypatch):
    """A job still in squeue after the wait must raise, not warn.

    'daqmgr stop' has to exit nonzero so the operator notices while start()'s check can
    still see the job; past UnkillableStepTimeout Slurm drops it from squeue and the
    check goes blind.  The message has to name the jobs -- start()'s own error only says
    that something is in the way.
    """
    pytest.importorskip("typer")
    import psalg.slurm.main as main_mod

    sbman = FakeSbman(
        {"x0_p0_s0_epix100_1_0": {"job_id": 111, "job_name": "epix100_1_0"}}
    )
    runner = make_runner(main_mod)
    runner.sbman = sbman
    runner.get_unique_prefix = lambda: "x0_p0_s0"
    install_slurm(monkeypatch, main_mod, sbman, polls_until_gone=10**6)

    # Expire the wait immediately instead of sleeping for STOP_WAIT_SECONDS.
    clock = iter([0.0] + [main_mod.STOP_WAIT_SECONDS + 1.0] * 10)
    monkeypatch.setattr(main_mod.time, "monotonic", lambda: next(clock))

    with pytest.raises(RuntimeError, match=r"still active .* 111 \(COMPLETING\)"):
        runner.stop(unique_ids="epix100_1_0")


def test_restart_does_not_submit_when_the_old_job_outlives_the_wait(monkeypatch):
    pytest.importorskip("typer")
    import psalg.slurm.main as main_mod

    sbman = FakeSbman(
        {"x0_p0_s0_epix100_1_0": {"job_id": 111, "job_name": "epix100_1_0"}}
    )
    runner = make_runner(main_mod)
    runner.sbman = sbman
    runner.get_unique_prefix = lambda: "x0_p0_s0"
    install_slurm(monkeypatch, main_mod, sbman, polls_until_gone=10**6)

    clock = iter([0.0] + [main_mod.STOP_WAIT_SECONDS + 1.0] * 10)
    monkeypatch.setattr(main_mod.time, "monotonic", lambda: next(clock))

    def fail_submit(verbose=False):
        raise AssertionError("submit must not run while the old job is still active")

    runner.submit = fail_submit

    # stop() raises first, so restart() never reaches start().
    with pytest.raises(RuntimeError, match="still active"):
        runner.restart(unique_ids="epix100_1_0")


def test_start_refuses_while_a_job_is_still_listed(monkeypatch):
    """The second safeguard, independent of stop()'s wait.

    COMPLETING counts as listed: get_job_info() calls squeue without --states, so a job
    that is still finishing is visible and start() must refuse.
    """
    pytest.importorskip("typer")
    import psalg.slurm.main as main_mod

    sbman = FakeSbman(
        {"x0_p0_s0_epix100_1_0": {"job_id": 111, "job_name": "epix100_1_0"}}
    )
    runner = make_runner(main_mod)
    runner.sbman = sbman
    runner.get_unique_prefix = lambda: "x0_p0_s0"

    def fail_submit(verbose=False):
        raise AssertionError("submit must not run while a job is still listed")

    runner.submit = fail_submit

    with pytest.raises(RuntimeError, match="running jobs using the same resources"):
        runner.start(unique_ids="epix100_1_0")


def test_stop_wait_sits_inside_the_slurm_timeout_window():
    """STOP_WAIT_SECONDS has a bound on each side; neither is arbitrary.

    Above KillWait (30 s) so a SIGTERM-ignoring process is given its full grace period,
    and below UnkillableStepTimeout (60 s) so that when we do give up the job is still
    in squeue for start() to see.
    """
    pytest.importorskip("typer")
    import psalg.slurm.main as main_mod

    assert main_mod.STOP_WAIT_SECONDS > 30   # KillWait
    assert main_mod.STOP_WAIT_SECONDS < 60   # UnkillableStepTimeout
