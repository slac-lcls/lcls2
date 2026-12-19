# Changelog

All notable changes to this project will be documented in this file.
See [docs/CHANGELOG_GUIDE.md](docs/CHANGELOG_GUIDE.md) for how to add entries.

## [Unreleased]

### Added

- Added a simple self-contained python script for controlling the small Jungfrau power supply @ddamiani [#405](https://github.com/slac-lcls/lcls2/pull/405)
- Added Jungfrau support to the GPU DRP: calibration constants from calibdb at BeginRun, CALIB recording of one module's raw data as the CPU DRP records it, and per-event packet damage. @rclaus2 [#391](https://github.com/slac-lcls/lcls2/pull/391)
- Added JungfrauSim, a GPU DRP simulator of one or more Jungfrau modules, verifiable with `sim_l1_verify`, with packet faults on demand (`sim_bad_packet`, `sim_packet_fault`, `sim_fault_first`); both GPU simulators now mark an L1Accept keepRaw every `sim_keep_raw` seconds (default 1, 0 for none) to exercise raw prescaling. @rclaus2 [#391](https://github.com/slac-lcls/lcls2/pull/391)
- Switched to split environments: two different conda environments and checkout for the DAQ and the analysis software (which includes AMI) [#101](https://github.com/slac-lcls/lcls2/pull/101)
- Added QSFP optical power monitoring for the KCU1500-based XPM (xpmkcu): `QSFPSTATUS` now reports per-lane TxPower/RxPower in mW, with NaN for a missing or unreadable QSFP. @CheolhongAn [#392](https://github.com/slac-lcls/lcls2/pull/392)
- Added the GPU DRP kwargs `readerSMs`, `trgInpGenSMs` and `reducerSMs`, setting the SM counts of the Reader, TrgInpGen and Reducer green contexts. @rclaus2 [#354](https://github.com/slac-lcls/lcls2/pull/354)
- Added `psdaq/AGENTS.md` and rules in `psdaq/docs/` for AI assistants editing the GPU DRP or reading DAQ measurements. @rclaus2 [#300](https://github.com/slac-lcls/lcls2/pull/300)
- Added sm_120 (RTX PRO 6000 Blackwell) to the CUDA architectures built. @rclaus2 [#300](https://github.com/slac-lcls/lcls2/pull/300)
- Added the GPU DRP metrics `DRP_tigSleeps` and `DRP_colBlocks`, counting when the trigger-input receiver sleeps and when the Collector blocks. @rclaus2 [#300](https://github.com/slac-lcls/lcls2/pull/300)
- Added ePixUHR calibration and a CALIB mode for taking darks to the GPU DRP, with the Reader/Reducer performance work that runs five GPU DRPs on one node at 33 kHz, and per-stage metrics. @rclaus2 [#269](https://github.com/slac-lcls/lcls2/pull/269)
- Added reading a `drp_pva` detector's serial number from `<prefix>SerialNumber_RBV`, for calibration. @chrisvam [#288](https://github.com/slac-lcls/lcls2/pull/288)
- Added the event builder metrics `TCtbO_TxOut<i>`, `MCtbO_TxOut<i>` and `TEB_TxOut<i>`, the writes outstanding on each DRP-to-TEB, DRP-to-MEB and TEB-to-DRP link, and `*_TxErCt`, their failed writes and timeouts. @rclaus2 [#313](https://github.com/slac-lcls/lcls2/pull/313)
- Add the `parkOnJump` kwarg to help with debugging jumping L1s when you need to keep the devGui running.
- Added initial support for DRP algorithm configuration via `configDB` management. [#113](https://github.com/slac-lcls/lcls2/pull/113)

### Changed

- Changed the TEB to write each DRP's Result at that DRP's own pebble index. Every DRP now sends the TEB an Input for each of its events (a 32 B header if it isn't in `buildDets`) and the TEB waits for all of them, so a DRP that stops sending is never silently trimmed; only a missing trigger contributor damages the event. The rule that no DRP may have more pebbles than the common readout group's is gone, and a DRP's pebble count is capped at 16M. `TEB_BtEnt` is now the number of Results per batch, and the new `TEB_PostCt` counts the TEB's writes to DRPs. @rclaus2 [#416](https://github.com/slac-lcls/lcls2/pull/416)
- @msdubrovin [#413](https://github.com/slac-lcls/lcls2/pull/413) - epixhr2x2 raw shape (288,384) doesn't match the broadcast shape (1,288,384) for calibration constants.
- Changed `timing` `eventcodes()` to unpack the 288 event code bits with numpy instead of a per event Python loop, about 27x faster per call. It now returns a numpy int64 array instead of a Python list, which matches its `amitypes.Array1d` annotation. @amandashack [#318](https://github.com/slac-lcls/lcls2/pull/318)
- Changed `buildDets` matching: the TEB and the DRPs both take a DRP's alias minus its `_<N>` segment suffix and match it exactly against the names, separated by commas and/or whitespace, instead of by substring. @rclaus2 [#411](https://github.com/slac-lcls/lcls2/pull/411)
- @msdubrovin [#403](https://github.com/slac-lcls/lcls2/pull/403) add backward compatability for old style detector short names
- @msdubrovin [#384](https://github.com/slac-lcls/lcls2/pull/384) Fix epix_dark_proc for epixuhr3x2 with missing panels
- Changed the GPU `TriggerPrimitive::event()` to take `state` as `unsigned const*`: primitives no longer advance it, TrgInpGen does. @rclaus2 [#378](https://github.com/slac-lcls/lcls2/pull/378)
- Changed the GPU DRP to mark the damage its detector policies and Reader find on each event, and to carry it into the TEB input as the CPU DRP does. @rclaus2 [#391](https://github.com/slac-lcls/lcls2/pull/391)
- Changed the GPU DRP to log a critical and abort when the Reader's `_event` or a reducer's kernels did not run for an event, instead of posting stale data. @rclaus2 [#378](https://github.com/slac-lcls/lcls2/pull/378)
- Changed the DRP executables (drp, drp_gpu, drp_bld, drp_pva, drp_udpencoder, tpr_trigger, epicsArch) to log a fatal exception before tearing down, so a fault in teardown no longer hides it; an unknown `-D` now names the registered types. @rclaus2 [#378](https://github.com/slac-lcls/lcls2/pull/378)
- Changed the GPU DRP and nearby event builder comments to keep only what the code needs, and shortened its privilege log messages. @rclaus2 [#356](https://github.com/slac-lcls/lcls2/pull/356)
- Changed every DAQ app to shut down on TERM through its normal reset instead of `exit(0)` from the signal handler, so `daqmgr stop` gives the Unconfigure/Disconnect teardown and dumps; a second signal exits at once. @rclaus2 [#355](https://github.com/slac-lcls/lcls2/pull/355)
- Changed control to run a Reset on TERM and Ctrl-C, so `daqmgr stop` disables L0. @rclaus2 [#355](https://github.com/slac-lcls/lcls2/pull/355)
- Changed the TEB, MEB and DRP to wait up to 5 s for their own TERM after a peer disconnects before treating it as fatal, and to abort instead of throwing on a fatal receiver error. @rclaus2 [#355](https://github.com/slac-lcls/lcls2/pull/355)
- @msdubrovin [#352](https://github.com/slac-lcls/lcls2/pull/352) Fix epix_dark_proc for epixuhr3x2 and epixm320
- @msdubrovin [#327](https://github.com/slac-lcls/lcls2/pull/327) epix_deploy_constants - exclude epixm320 from the panel loop
- @msdubrovin [#324](https://github.com/slac-lcls/lcls2/pull/324) epix_deploy_constants - add loop over segments for constants merging
- @msdubrovin [#293](https://github.com/slac-lcls/lcls2/pull/293) extend command det_dark_proc with --ctdepl, rename alvium.py to epics2d.py, merge it with axis.py
- Changed the GPU DRP's trigger-input receiver to back off when there are no triggers instead of keeping a core at 100%, and its Collector to time out partial TEB batches as the CPU DRP does. @rclaus2 [#300](https://github.com/slac-lcls/lcls2/pull/300)
- Changed the TEB, MEB and DRP to detect a reused or overwritten RDMA buffer slot when it happens and report the source, slot and pulse IDs; `-k eb_slot_check=0` turns this off. @rclaus2 [#289](https://github.com/slac-lcls/lcls2/pull/289)
- Changed control's BeginRun phase 1 timeout from 6 s to 12 s, since fetching calibration constants can take several seconds. @rclaus2 [#269](https://github.com/slac-lcls/lcls2/pull/269)
- Changed the DAQ and psana tests to run on every push to a PR. @mavaylon1 [#267](https://github.com/slac-lcls/lcls2/pull/267)
- Changed an event builder write that stays blocked to fail after 30 s instead of 300 s, and to abort, naming the peer, where carrying on would lose a transition buffer. @rclaus2 [#313](https://github.com/slac-lcls/lcls2/pull/313)

### Deprecated

### Removed

- Removed the stale `psdaq/drpGpu/FINDINGS.md`, `RULES.md` and `TODO.md`. @rclaus2 [#300](https://github.com/slac-lcls/lcls2/pull/300)

### Fixed

- Fixed DRPs in a slower readout group aborting with `Pulse IDs differ` when the TEB overwrote a Result they still held, and two log floods with more than one TEB (`Pulse ID did not advance: X <= X` on every DRP, `*** No progress begins` on timing). The DRP now checks that the pulse IDs of all its datagrams, L1Accepts and transitions together, advance. @rclaus2 [#416](https://github.com/slac-lcls/lcls2/pull/416)
- Fixed the Cube and Window triggers' Configure JSON (cubeinfo) not reaching the timing DRP: the TEB now forwards a Configure Result larger than one Result slot. @rclaus2 [#416](https://github.com/slac-lcls/lcls2/pull/416)
- Fixed MPI cleanup to check every distinct EventBuilder and BigData rank for final transitions and consume follow-up requests before termination. @monarin [#385](https://github.com/slac-lcls/lcls2/pull/385)
- Fixed `buildAll: 0`: Configure timed out on every DRP left out of `buildDets`, because the TEB took its contract from Connect, not from the trigger config; Configure now fails if no index source DRP is in `buildDets`. @rclaus2 [#411](https://github.com/slac-lcls/lcls2/pull/411)
- Fixed `Drp::Jungfrau` keeping the first Connect's module IDs after a reconnect, `daqstate` raising TypeError on an unanswered status query, and the GPU DRP's teardown after a Configure that failed part way. @rclaus2 [#391](https://github.com/slac-lcls/lcls2/pull/391)
- Fixed a SEQ:INS put timing out once all 64 sub-sequence slots on an XPM sequence engine are in use, and each retry leaking BRAM under a bogus index -3; the insert now fails right away with "Sequence failed". @chrisvam [#395](https://github.com/slac-lcls/lcls2/pull/395)
- Fixed the GPU DRP's handling of broken events (an L1Accept or SlowUpdate without the common readout group, or a SlowUpdate missing another readout group), which aborted the run: they now take the TEB bypass and are freed in order without being reduced, recorded or monitored (`TCtbI_BypCt` counts them), and the TEB no longer posts a Result batch across an index gap, which made DRPs read a stale Result.  A DRP's idle TEB receiver now releases bypassed events after 10 ms rather than 100 ms, which capped a DRP seeing few common-readout-group events near its pebble count per 100 ms.  A DMA error now aborts at once with its own message, rather than one event later on a misleading evtCounter jump; a jump, or any other transition without the common readout group, also aborts.  `-k breakEvery=N` breaks every Nth L1Accept or SlowUpdate, for testing. @rclaus2 [#404](https://github.com/slac-lcls/lcls2/pull/404), fixes [#399](https://github.com/slac-lcls/lcls2/issues/399)
- Fixed GPU DRP Reader blocks that start after block 0 has finished skipping their pixels with no damage set: each graph's loop kernel now advances its state, and `_event` is capped at 32 registers so its grid runs in one wave on sm_90. @rclaus2 [#378](https://github.com/slac-lcls/lcls2/pull/378)
- Fixed the PFPL reducer clearing only a quarter of its carry array each event, which could silently corrupt its output offsets and sizes. @rclaus2 [#378](https://github.com/slac-lcls/lcls2/pull/378)
- Fixed control in common readout group mode (`-c`) to always select the hidden timing DRP in the platform's readout group, and to refuse alloc without it, so a missed rollcall can no longer leave it deselected with no way to re-select it in the GUI. @chrisvam [#371](https://github.com/slac-lcls/lcls2/pull/371)
- Fixed shared-memory DataSources (e.g. AMI) logging spurious `Unrecognized kwarg=supervisor` / `supervisor_ip_addr` warnings; these kwargs are valid and used by `ShmemDataSource`. @chrisvam [#342](https://github.com/slac-lcls/lcls2/pull/342)
- Fixed the GPU DRP hanging for 30 s until Slurm's SIGKILL on `daqmgr stop`, and the CPU DRP hanging in `Py_Finalize` on pyrogue Root threads once it shut down cleanly. @rclaus2 [#355](https://github.com/slac-lcls/lcls2/pull/355)
- Fixed daqmgr logs losing their tail when a job is cancelled: the batch script now `exec`s `srun`. @rclaus2 [#355](https://github.com/slac-lcls/lcls2/pull/355)
- Fixed the CPU DRP posting a zeroed TEB batch ("Pulse ID did not advance") when stopped from Running, and three GPU DRP teardown faults: a null Reader on reset before Configure, a SEGV in `cuFileDriverClose()`, and a failing ioctl with the simulator. @rclaus2 [#355](https://github.com/slac-lcls/lcls2/pull/355)
- Fixed BeginRun spending time looking up calibration constants for the config-only `epixuhrhw` detector, which has none (8-12 s when the calib DB is busy). @chrisvam [#353](https://github.com/slac-lcls/lcls2/pull/353)
- Fixed a DRP with few DMA buffers deadlocking at high trigger rates: the pebble now defaults to more than `MAX_TEBS` TEB batches (512 buffers), and a smaller or non-power-of-2 `pebbleBufCount` is refused at startup. @rclaus2 [#350](https://github.com/slac-lcls/lcls2/pull/350)
- Fixed the GPU DRP not finding a multi-panel ePixUHR detector's calibration constants from one panel's serial number, and taking panel 0's constants for every panel. A failed fetch now tells the operator "failed to fetch calibration constants", with the details in the log. @rclaus2 [#348](https://github.com/slac-lcls/lcls2/pull/348)
- Fixed BeginRun taking minutes with many scalar PVA detectors: psana no longer looks up calibration constants for detector types that never use them (pv, BLD, timing, epics, wave8, hsd, ...), so they also no longer get another detector's constants from the detector DB. @chrisvam [#333](https://github.com/slac-lcls/lcls2/pull/333)
- Fixed epixuhr `raw()`/`calib()` padding to `max(segment number)+1` panels when only some panels are read out. They now return one panel per read-out segment, matching the full-detector constants and geometry found by partial-name matching, so `image()` works. @chrisvam [#338](https://github.com/slac-lcls/lcls2/pull/338)
- Fix bug that causes non-recorded shmem data with run number zero to not use the latest calibration constants @chrisvam [#322](https://github.com/slac-lcls/lcls2/pull/322)
- Fixed missing h5 data overflow error created by move to numpy2. @chrisvam [#303](https://github.com/slac-lcls/lcls2/pull/303)
- Fixed calibration prefetch replacing usable cached constants with empty fetch results, and prevented unreadable caches or caches with incompatible detector IDs from being used to prepare detector caches. @chrisvam @monarin [#323](https://github.com/slac-lcls/lcls2/pull/323)
- Fixed the 1 ms waits in the TEB batch timeout, `EbLfServer::pend()` and `SPSCQueue::pop()` ending early because they were timed on a clock that steps every ~1 ms. TEB, MEB and DRP threads blocked up to ~1000 times a second at full rate, and TEB batches were flushed early. @rclaus2 [#300](https://github.com/slac-lcls/lcls2/pull/300)
- Fixed a GPU DRP hanging on its first event when its trigger primitive has no GPU `event()`, or when it is not in `buildDets`. The first now fails Configure with a message. @rclaus2 [#300](https://github.com/slac-lcls/lcls2/pull/300)
- Fixed `MebContributor::post()` copying an L1Accept into the MEB buffer before checking its size. @rclaus2 [#300](https://github.com/slac-lcls/lcls2/pull/300)
- Fixed `NoOpReducer` reading GPU device 0's properties instead of the DRP's own GPU's. @rclaus2 [#300](https://github.com/slac-lcls/lcls2/pull/300)
- Fixed psana SMD callbacks restarting their step and event counters at chunk boundaries, which could skip selected steps or repeat event-selection windows in serial and MPI processing. @monarin [#287](https://github.com/slac-lcls/lcls2/pull/287)
- Fixed parallel psana hanging silently when the MPI layout leaves an EventBuilder with no BigData ranks. `Communicators` now rejects such layouts up front with the numbers spelled out. @amandashack [#249](https://github.com/slac-lcls/lcls2/pull/249)
- Fixed a multi-lane DRP stalling silently when one lane stops delivering, as in #273. The reader now logs, once, which lanes arrived and which are missing for the stuck event, and counts it in the `drp_num_lane_stalls` metric. A partial event left by the stall no longer survives a Reset or an evtCounter restart, where it used to combine with the next event into a duplicate transition and abort the DRP; such events are counted in `drp_num_stale_events`. @rclaus2 [#282](https://github.com/slac-lcls/lcls2/pull/282)
- Fixed `XtcMonitorServer` and `ShmemClient` not saying why `mq_open` failed. They now name the exceeded system limit (e.g. `fs.mqueue.msg_max`) or other cause and how to fix it, and errors no longer appear ahead of earlier output in logs. @rclaus2 [#276](https://github.com/slac-lcls/lcls2/pull/276)
- Fixed `epix100_config`, `epixquad_config`, and `epixquad1kfps_config` so the PCIe firmware package is imported against its own copy of surf instead of the FEB package's copy. @ruck314 [#252](https://github.com/slac-lcls/lcls2/pull/252)
- Fixed crash of epix100_monitor_ioc process on startup due to a missing import @ddamiani [#295](https://github.com/slac-lcls/lcls2/pull/295)
- Fixed large event builder writes stalling indefinitely on the libfabric `tcp` provider, which hung the MEB on Configure at UED (#277): every write now completes, and writes on a link that goes quiet keep moving. @rclaus2 [#313](https://github.com/slac-lcls/lcls2/pull/313)
- Fixed a CPU DRP occasionally leaving an event out of every batch at high rate, so it was never processed or freed and the TEB later aborted with "missing src" and "Pulse ID did not advance". New metrics `drp_num_batch_gaps` and `drp_num_collector_skips` count batch gaps and skipped events, and an inadequate MEMLOCK limit is now a warning rather than fatal. @rclaus2 [#329](https://github.com/slac-lcls/lcls2/pull/329)
- Fixed argument passing in Jungfrau geometry routines which throw hard errors after the move to NumPy v2.
- Fixed psana silently truncating XTC paths longer than 200 characters by storing filenames as Python lists instead of fixed-width NumPy arrays, and fixed its Logger wrapper's missing `exception()` method masking setup errors in `files=` mode. @monarin [#345](https://github.com/slac-lcls/lcls2/pull/345)
- Fixed calib debug string being calculated at full size when only 100 bytes are printed. @kmecseki [#359](https://github.com/slac-lcls/lcls2/pull/359)
- Fixed crash on dealloc/realloc with ePixUHR3x2 if you've already configured once. @gadorlhiac [#400](https://github.com/slac-lcls/lcls2/pull/400)
- Fixed missing openmp support from parallelreader, smdreader psana extensions and adding missing parallel_pread. @kmecseki [#401] (https://github.com/slac-lcls/lcls2/pull/401)
