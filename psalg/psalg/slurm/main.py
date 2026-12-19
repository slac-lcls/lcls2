import typer
from typing_extensions import Annotated
import time
import asyncio
import socket
from psalg.slurm.utils import SbatchManager, run_slurm, run_slurm_with_retries, build_sbatch_env
from psalg.slurm.subproc import SubprocHelper
import os
import sys
from subprocess import DEVNULL, Popen
from psalg.slurm.config import Config
import tempfile

LOCALHOST = socket.gethostname()
MAX_RETRIES = 30
# How long stop() waits for cancelled jobs to leave squeue.  This has to sit inside a
# window bounded on both sides:
#
#   lower -- after scancel, Slurm gives a step up to KillWait (30 s on the DAQ nodes) to
#     exit before SIGKILL, and the job stays in squeue (COMPLETING) until it has.  The
#     slowest of 8150 cancelled DAQ jobs since 2026-10 took 36 s, measured from each
#     job's last step ending in sacct; 35 s would have been too short for more than half
#     of the jobs that needed the SIGKILL.
#   upper -- it must stay BELOW UnkillableStepTimeout (60 s).  Past that Slurm gives up
#     on an unkillable step, drains the node and lets the job go terminal, so the job
#     leaves squeue while the process may still hold its device.  stop() would then read
#     that absence as success and start()'s check would have nothing left to see.
#
# Raising this to "be safer" breaks the guarantee: giving up while the job is still in
# squeue is exactly what lets start() refuse.
STOP_WAIT_SECONDS = 40
DAQMGR_DEBUG_TRACEBACK = "DAQMGR_DEBUG_TRACEBACK"
DAQMGR_DEBUG_TRACEBACK_TRUE_VALUES = {"1", "true", "yes", "on"}


def daqmgr_debug_traceback_enabled():
    return (
        os.environ.get(DAQMGR_DEBUG_TRACEBACK, "").lower()
        in DAQMGR_DEBUG_TRACEBACK_TRUE_VALUES
    )


class DaqmgrUserError(Exception):
    """Operator-facing error that should be printed without a traceback."""


class Runner:
    # paths
    PATH_XTERM = "/usr/bin/xterm"
    PATH_TELNET = "/usr/bin/telnet"
    PATH_LESS = "/usr/bin/less"
    PATH_CAT = "/bin/cat"

    def __init__(self, configfilename, as_step=False, verbose=False, output=None):
        # Allowing users' code to do relative 'import' in config file
        sys.path.append(os.path.dirname(configfilename))
        config_dict = {"platform": None, "station": 0, "config": None}
        try:
            exec(
                compile(open(configfilename).read(), configfilename, "exec"),
                {},
                config_dict,
            )
        except Exception as exc:
            raise DaqmgrUserError(f"Error parsing configuration file: {exc}") from None
        self.platform = config_dict["platform"]
        self.configfilename = configfilename
        # Check if we are getting main or derived config file
        if config_dict["config"] is None:
            if "procmgr_config" not in config_dict:
                raise DaqmgrUserError(
                    "Error parsing configuration file: missing procmgr_config"
                )
            config = Config(config_dict["procmgr_config"])
            self.config = config.main_config
        else:
            self.config = config_dict["config"].select_config
        # Find xpm number
        self.xpm_id = 99
        if "control" in self.config:
            cmd_tokens = self.config["control"]["cmd"].split()
            for cmd_index, cmd_token in enumerate(cmd_tokens):
                if cmd_token == "-x":
                    self.xpm_id = int(cmd_tokens[cmd_index + 1])
        # Set station id
        self.station = int(config_dict["station"])

        self.sbman = SbatchManager(
            configfilename,
            self.xpm_id,
            self.platform,
            self.station,
            as_step,
            verbose,
            output=output,
        )
        self.proc = SubprocHelper()
        self.parse_config()

    def parse_config(self):
        """Extract commands from the cnf file
        Data are stored in:
        1. sbjob: dictionary containing cmd and its details per node basis
        2. node_features: list of features per node as obtained by sinfo
        """
        use_feature = True
        for config_id, config_detail in self.config.items():
            # TODO: This needs fixing. We force 'host' keyword at reading in.
            if "host" in config_detail:
                use_feature = False

        if use_feature:
            node_features = self.sbman.get_node_features()
        else:
            node_features = None

        data = {}
        for config_id, config_detail in self.config.items():
            config_detail["comment"] = self.sbman.get_comment(config_id)
            if use_feature:
                found_node = None
                for node, features in node_features.items():
                    for feature, occupied in features.items():
                        if occupied:
                            continue
                        if config_id == feature:
                            node_features[node][feature] = 1
                            found_node = node
                            break
                if not found_node:
                    node = LOCALHOST
                else:
                    node = found_node
            else:
                node = config_detail["host"]
            if node not in data:
                job_details = {}
                job_details[config_id] = config_detail
                data[node] = job_details
            else:
                job_details = data[node]
                if config_id in job_details:
                    msg = f"Error: cannot create more than one {config_id} on {node}"
                    raise NameError(msg)
                else:
                    job_details[config_id] = config_detail
        self.sbjob = data
        self.node_features = node_features
        return

    def get_unique_prefix(self):
        return f"x{self.xpm_id}_p{self.platform}_s{self.station}"

    def submit(self, verbose=False):
        """
        Submits the sbatch script using a temporary file.

        Uses tempfile to safely write the sbatch script, ensuring it's uniquely named
        and automatically cleaned up after submission. The script file persists just
        long enough for sbatch to read it.
        """
        rc = 0
        with tempfile.NamedTemporaryFile("w", delete=True, suffix=".sh") as tmpfile:
            tmpfile.write(self.sbman.sb_script)
            tmpfile.flush()  # Make sure content is written to disk
            env = build_sbatch_env()
            rc = asyncio.run(
                self.proc.run_exec(
                    ["sbatch", tmpfile.name],
                    env=env,
                    echo_output=verbose,
                )
            )
        return rc

    def _select_config_ids(self, unique_ids):
        config_ids = list(self.config.keys())
        if unique_ids is not None:
            config_ids = unique_ids.split(",")
        return config_ids

    def _exists(self, unique_ids=None, strict=False):
        """Check if the config matches any existing jobs"""
        job_exists = False
        job_details = self.sbman.get_job_info(strict=strict)

        config_ids = self._select_config_ids(unique_ids)

        for config_id in config_ids:
            comment = self.sbman.get_comment(config_id)
            if comment in job_details:
                job_exists = True
                break
        return job_exists

    def _check_unique_ids(self, unique_ids):
        """Check user's input unique IDs with cnf file"""
        if unique_ids is None:
            return True
        config_ids = unique_ids.split(",")
        for config_id in config_ids:
            if config_id not in self.config:
                msg = f"Error: cannot locate {config_id} in the cnf file"
                raise RuntimeError(msg)
        return True

    def show_status(self, quiet=False):
        job_details = self.sbman.get_job_info()
        sacct_details = self.sbman.get_job_info(use_sacct=True)
        result_list = []
        if not quiet:
            print(
                "%20s %12s %10s %40s" % ("Host", "UniqueID", "Status", "Command+Args")
            )
        for config_id, detail in self.config.items():
            comment = self.sbman.get_comment(config_id)
            statusdict = {}
            statusdict["showId"] = config_id
            if comment in job_details:
                job_detail = job_details[comment]
                statusdict["status"] = job_detail["state"]
                statusdict["host"] = job_detail["nodelist"]
                statusdict["logfile"] = job_detail["logfile"]
                statusdict["job_id"] = job_detail["job_id"]
            elif comment in sacct_details:
                sacct_detail = sacct_details[comment]
                statusdict["status"] = "COMPLETED"
                statusdict["host"] = sacct_detail["nodelist"]
                statusdict["logfile"] = sacct_detail["logfile"]
                statusdict["job_id"] = sacct_detail["job_id"]
            else:
                statusdict["status"] = "COMPLETED"
                nodelist = LOCALHOST
                if "host" in detail:
                    nodelist = detail["host"]
                statusdict["host"] = nodelist
                statusdict["logfile"] = ""
                statusdict["job_id"] = ""
            if not quiet:
                print(
                    "%20s %12s %10s %40s"
                    % (
                        statusdict["host"],
                        statusdict["showId"],
                        statusdict["status"],
                        detail["cmd"],
                    )
                )
            # add dictionary to list
            result_list.append(statusdict)
        return result_list

    def _cancel(self, slurm_job_ids):
        run_slurm("scancel", *slurm_job_ids)

    def start(self, unique_ids=None, verbose=False):
        """Submit the selected jobs.

        Refuses if any of them are still listed by squeue.  COMPLETING counts as listed:
        the process may still hold its device, so starting a replacement now is what lets
        two of them open the same /dev/datadev_N."""
        self._check_unique_ids(unique_ids)
        if self._exists(unique_ids=unique_ids, strict=True):
            msg = "Error: found one or more running jobs using the same resources"
            raise RuntimeError(msg)
        if self.sbman.as_step:
            self.sbman.generate_as_step(self.sbjob, self.node_features)
            if self.submit(verbose=verbose) != 0:
                print(f"Error: Submitting as-step slurm job for {self.configfilename} failed")
        else:
            config_ids = self._select_config_ids(unique_ids)
            for node, job_details in self.sbjob.items():
                for job_name, details in job_details.items():
                    if job_name in config_ids:
                        self.sbman.generate(node, job_name, details, self.node_features)
                        if self.submit(verbose=verbose) != 0:
                            print(f"Error: Submitting slurm job {job_name} failed")
                            config_ids.remove(job_name)
            for node, job_details in self.sbjob.items():
                for job_name, details in job_details.items():
                    if job_name in config_ids:
                        if "flags" in details:
                            if details["flags"].find("x") > -1:
                                job_state = None
                                for i in range(MAX_RETRIES):
                                    if self._exists(unique_ids=job_name, strict=True):
                                        job_details = self.sbman.get_job_info(strict=True)
                                        job_state = job_details[details["comment"]][
                                            "state"
                                        ]
                                        if i == 0:
                                            print(
                                                f"Waiting for slurm job {job_name} ({job_state}) to start for attaching xterm..."
                                            )
                                        if job_state == "RUNNING":
                                            break
                                    time.sleep(1)
                                if job_state is not None:
                                    #time.sleep(
                                    #    1
                                    #)  # Still need to wait! even if job is already in RUNNING state
                                    ldProcStatus = self.show_status(quiet=True)
                                    self.spawnConsole(job_name, ldProcStatus, False)

    def stop(self, unique_ids=None, skip_wait=False, verbose=False):
        """Cancel jobs with comment matched with the unique identifier (xXPM_pPLATFORM_sSTATION_*).
        The action is either for all unique_ids or the given ones if specified.

        Each job is submitted with their unique comment. We can stop all the processes
        by looking at the given cnf and match the comment (see below for detail) with
        comment returned by slurm.

        Unless skip_wait is set, waits up to STOP_WAIT_SECONDS for the cancelled jobs to
        leave squeue and raises RuntimeError if any are still there afterwards."""
        self._check_unique_ids(unique_ids)
        job_details = self.sbman.get_job_info(strict=True)

        config_ids = []
        if unique_ids is not None:
            config_ids = unique_ids.split(",")

        unique_prefix = self.get_unique_prefix()

        job_ids = []
        for comment, job_detail in job_details.items():
            if comment.startswith(unique_prefix) and (
                job_detail["job_name"] in config_ids or not config_ids
            ):
                job_ids.append(str(job_detail["job_id"]))
        if len(job_ids) == 0:
            # Not an error: restarting a process that already died is a normal no-op.
            if verbose:
                print("No matching jobs to cancel")
            return
        self._cancel(job_ids)

        if not skip_wait:
            deadline = time.monotonic() + STOP_WAIT_SECONDS
            i = 0
            while True:
                result = run_slurm("squeue",
                                   "--noheader",
                                   "--jobs",
                                   ",".join(sorted(job_ids)),
                                   "--format=%i|%T",
                                   check=True,
                                   capture_output=True)
                if verbose:
                    if i == 0:
                        print("Waiting for job IDs:")
                    print([x.split('|')[0] for x in result.stdout.splitlines()])

                active = {}
                for line in result.stdout.splitlines():
                    if not line.strip():
                        continue
                    job_id, state = line.split("|", 1)
                    active[job_id.strip()] = state.strip()

                # Jobs missing from squeue are no longer active.
                if not active:
                    return

                if time.monotonic() >= deadline:
                    # Raise rather than warn: a job that outlives the wait still holds
                    # its device, so 'daqmgr stop' must exit nonzero and daqstat must
                    # show it.  restart() relies on this too -- it is the only report
                    # that names the jobs; start()'s check only says that some job is
                    # in the way.
                    remaining = ", ".join(
                        f"{job_id} ({state})" for job_id, state in sorted(active.items())
                    )
                    raise RuntimeError(
                        f"jobs still active {STOP_WAIT_SECONDS} s after scancel: "
                        f"{remaining}"
                    )

                i += 1
                time.sleep(1.0)


    def restart(self, unique_ids=None, verbose=False):
        """Stop the selected jobs, wait for them to leave squeue, then start them again.

        Both safeguards stay on: stop() waits for the old jobs to finish exiting, and
        start() refuses if any are still listed.  Skipping them lets the new job open a
        device -- e.g. a KCU's /dev/datadev_N, and reset its timing link -- while the old
        process still has it open.

        This is not interchangeable with running 'daqmgr stop' and 'daqmgr start' by
        hand.  start()'s check can only see a job while it is still in squeue, and an
        unkillable step leaves squeue once UnkillableStepTimeout expires; calling start()
        on the next line keeps the check inside that window, whereas an operator typing
        the second command may not be."""
        self.stop(unique_ids=unique_ids, verbose=verbose)
        self.start(unique_ids=unique_ids, verbose=verbose)

    def get_statusdict(self, config_id, ldProcStatus):
        """Uses exclusively by spawnX definitions to retreive slurm jobid
        from the given status details"""
        result = {}
        for statusdict in ldProcStatus:
            if statusdict["showId"] == config_id:
                result = statusdict
                break
        return result

    def spawnConsole(self, config_id, ldProcStatus, large=False):
        rv = 1  # return value (0=OK, 1=ERR)
        job_id = ""
        result = self.get_statusdict(config_id, ldProcStatus)
        if result:
            job_id = result["job_id"]

        if not job_id:
            print("spawnConsole: process '%s' not found" % config_id)
        else:
            try:
                cmd = f"sattach {job_id}.0"
                if large:
                    args = [
                        self.PATH_XTERM,
                        "-bg",
                        "midnightblue",
                        "-fg",
                        "white",
                        "-fa",
                        "18",
                        "-T",
                        config_id,
                        "-e",
                        cmd,
                    ]
                else:
                    args = [self.PATH_XTERM, "-T", config_id, "-e", cmd]

                Popen(
                    args,
                    stdin=DEVNULL,
                    stdout=DEVNULL,
                    stderr=DEVNULL,
                    start_new_session=True,
                )
            except Exception:
                print("spawnConsole failed for process '%s'" % config_id)
            else:
                rv = 0
        return rv

    def spawnLogfile(self, config_id, ldProcStatus, large=False):
        rv = 1  # return value (0=OK, 1=ERR)
        logfile = ""
        result = self.get_statusdict(config_id, ldProcStatus)
        if result:
            logfile = result["logfile"]

        if not os.path.exists(logfile) or not logfile:
            print(f"spawnLogfile: process {config_id} logfile not found ({logfile})")
        else:
            try:
                if large:
                    args = [
                        self.PATH_XTERM,
                        "-bg",
                        "midnightblue",
                        "-fg",
                        "white",
                        "-fa",
                        "18",
                        "-T",
                        config_id,
                        "-e",
                        self.PATH_LESS,
                        "+F",
                        logfile,
                    ]
                else:
                    args = [
                        self.PATH_XTERM,
                        "-T",
                        config_id,
                        "-e",
                        self.PATH_LESS,
                        "+F",
                        logfile,
                    ]
                Popen(
                    args,
                    stdin=DEVNULL,
                    stdout=DEVNULL,
                    stderr=DEVNULL,
                    start_new_session=True,
                )
            except Exception:
                print("spawnLogfile failed for process '%s'" % config_id)
            else:
                rv = 0
        return rv


def main(
    subcommand: Annotated[
        str, typer.Argument(help="Available options: [start, stop, restart, status]")
    ],
    cnf_file: Annotated[
        str, typer.Argument(help="Configuration file with .py extension.")
    ],
    unique_ids: Annotated[
        str,
        typer.Argument(
            help="A comma separated string containing selected processes (e.g. timing0,teb0)."
        ),
    ] = None,
    as_step: Annotated[
        bool, typer.Option(help="Submit DAQ processes as slurm job steps.")
    ] = False,
    interactive: Annotated[
        bool,
        typer.Option(
            help="Display results in a separate window for supported subcommands."
        ),
    ] = False,
    verbose: Annotated[
        bool,
        typer.Option(
            "--verbose",
            "-v",
            help="Print out sbatch script(s) submitted by daqmgr and warnings",
        ),
    ] = False,
    output: Annotated[
        str,
        typer.Option(
            "--output", "-o", help="Specify output path for process log files."
        ),
    ] = None,
):
    runner = Runner(cnf_file, as_step=as_step, verbose=verbose, output=output)
    if subcommand == "start":
        runner.start(unique_ids=unique_ids, verbose=verbose)
    elif subcommand == "stop":
        runner.stop(unique_ids=unique_ids, verbose=verbose)
    elif subcommand == "restart":
        runner.restart(unique_ids=unique_ids, verbose=verbose)
    elif subcommand == "status":
        runner.show_status()
    else:
        print(f"Unrecognized subcommand: {subcommand}")


def _do_main():
    app = typer.Typer(
        add_completion=False,
        pretty_exceptions_show_locals=False,
    )
    app.command()(main)
    try:
        app()
    except typer.Exit as exc:
        return exc.exit_code
    except DaqmgrUserError as exc:
        if daqmgr_debug_traceback_enabled():
            raise
        print(exc, file=sys.stderr)
        return 1
    except Exception as exc:
        if daqmgr_debug_traceback_enabled():
            raise
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(_do_main())
