"""FlyBinCube (examples/fly_bin_cube.py, random test bins) against a CPU
reference, in any mode.

  gpu  stage : run the stateful fly-bin task; every rank writes its sink
               records (one per bin) to DIR/fly.rank<R>.npz + .json
  merge stage: ADD records with the same bin key over all ranks, then build
               the CPU reference -- per event, bin = bin_of_timestamp(ts),
               sum each present segment's raw words into that bin -- and
               require exact equality of sums and counts for every bin, and
               that every event is counted exactly once.

  PS_PARALLEL=none   python fly_bin_validate.py gpu   --out DIR
  PS_PARALLEL=legate legate ...  fly_bin_validate.py gpu   --out DIR
  mpirun/srun ...    python fly_bin_validate.py gpu   --out DIR      (PS_PARALLEL=mpi)
  PS_PARALLEL=none   python fly_bin_validate.py merge --out DIR
"""
import argparse
import json
import os
import sys
from functools import partial
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "examples"))

OPTS = dict(exp="mfx100852324", run=77, dir="/sdf/data/lcls/ds/prj/public01/xtc",
            detectors=["jungfrau", "timing"])


def binning_of(a):
    """The Binning declaration, or None for the timestamp-hash test bins."""
    if not a.bin_detector:
        return None
    import numpy as _np
    from psana.gpu import Binning
    return Binning(detector=a.bin_detector, field=a.bin_field,
                   edges=_np.linspace(a.bin_lo, a.bin_hi, a.bins + 1))


def opts(a):
    o = dict(OPTS)
    if a.dir:
        o["dir"] = a.dir
    if a.events:
        o["max_events"] = a.events
    if a.bin_detector and a.bin_detector not in o["detectors"]:
        # The detector selection restricts what run.Detector() can resolve, so
        # the binning detector has to be in it -- in the GPU run AND in the
        # reference, which is why this lives in the shared opts().
        o["detectors"] = list(o["detectors"]) + [a.bin_detector]
    return o


def rank_id():
    if os.environ.get("PS_PARALLEL", "mpi") == "mpi":
        from mpi4py import MPI
        return MPI.COMM_WORLD.Get_rank()
    return int(os.environ.get("OMPI_COMM_WORLD_RANK", 0))


def gpu(a):
    from psana import DataSource
    from psana.gpu import GpuTask
    from fly_bin_cube import FlyBinCube
    sink = []
    workers = []

    def factory():
        w = FlyBinCube("jungfrau", n_bins=a.bins, burst_ns=a.burst_ns, cache_slots=a.cache_slots)
        workers.append(w)
        return w
    extra = {}
    if a.bulk is not None:
        extra["gpu_bulk_read"] = (a.bulk == "on")
    ds = DataSource(gpu_det="jungfrau", n_gpu_streams=2, batch_size=a.batch_size, **extra,
                    gpu_fn=GpuTask(factory=factory,
                                   inputs=["jungfrau.raw"],
                                   binning=binning_of(a),
                                   state_bytes_per_stream=FlyBinCube.state_bytes(
                                       a.bins, 32, cache_slots=a.cache_slots),
                                   aggregate_outputs=(FlyBinCube.declared_outputs(a.bins, 32)
                                                      if a.declared else FlyBinCube.OUTPUTS),
                                   aggregate_sink=sink.append),
                    **opts(a))
    import time as _t
    run = next(ds.runs())
    seen, t_first, t_warm = [], None, None
    for evt in run.events():
        if t_first is None:
            t_first = _t.perf_counter()
        seen.append(int(evt.timestamp))
        if len(seen) == a.warmup:
            t_warm = _t.perf_counter()
    t_end = _t.perf_counter()          # includes end_run (worker export), as a user sees it
    r = rank_id()
    recs = [x for x in sink if x.name == "cube"]
    if not seen and not recs:
        return                         # smd0 / eb ranks under MPI
    arrays, meta = {}, []
    for i, x in enumerate(recs):
        arrays[f"sums_{i}"] = x.fields["sums"]
        arrays[f"counts_{i}"] = x.fields["counts"]
        meta.append(dict(key=int(x.key), begin_ts=x.begin_ts, complete=bool(x.complete),
                         final=bool(x.final), truncated=bool(x.truncated),
                         streams=list(x.streams)))
    out = Path(a.out)
    np.savez(out / f"fly.rank{r}.npz", **arrays)
    # The probe/throw-away instances never processed a batch; report the rest.
    stats = [w.stats for w in workers if w.stats["batches"]]
    tot = {k: sum(st[k] for st in stats) for k in ("batches", "runs", "evictions", "spill_bytes")}
    timing = dict(n=len(seen), wall=(t_end - t_first) if t_first else 0.0,
                  timed_n=max(0, len(seen) - a.warmup),
                  timed=(t_end - t_warm) if t_warm else 0.0)
    (out / f"fly.rank{r}.json").write_text(json.dumps(dict(
        rank=r, events=seen, records=meta, stats=tot, timing=timing,
        mode=os.environ.get("PS_PARALLEL", "mpi"), declared=bool(a.declared))))
    print(f"FLY_GPU rank={r} events={len(seen)} records={len(recs)} "
          f"bins={sorted({m['key'] for m in meta})[:8]} batches={tot['batches']} "
          f"runs/batch={tot['runs'] / max(1, tot['batches']):.2f} evictions={tot['evictions']} "
          f"spill={tot['spill_bytes'] / 2**20:.0f}MiB", flush=True)


def reference(a, shape, n_bins):
    """CPU reference: (sums {bin: array}, counts {bin: int}, n_events).

    --ref-cache FILE: load it if present, else compute and save it -- the
    reference depends only on (run, events, bins, burst), not on the mode."""
    if a.ref_cache and os.path.exists(a.ref_cache):
        z = np.load(a.ref_cache)
        # nb may be absent in a cache written before declarative binning.
        return ({b: z[f"s{b}"] for b in range(n_bins)},
                {b: int(z["c"][b]) for b in range(n_bins)}, int(z["n"]),
                int(z["nb"]) if "nb" in z else 0)
    out = _reference(a, shape, n_bins)
    if a.ref_cache:
        np.savez(a.ref_cache, n=out[2], nb=out[3],
                 c=np.array([out[1][b] for b in range(n_bins)]),
                 **{f"s{b}": out[0][b] for b in range(n_bins)})
    return out


def _reference(a, shape, n_bins):
    from psana import DataSource
    from fly_bin_cube import bin_of_timestamp
    run = next(DataSource(**opts(a)).runs())
    key = ("jungfrau", "raw")
    # Mirror exactly the bin source the GPU run used: the declared detector
    # field through the same Binning.digitize, or the timestamp hash.
    binning = binning_of(a)
    reader = None
    if binning is not None:
        from psana.gpu.gpu_binning import resolve_field
        reader = resolve_field(run.Detector(binning.detector), binning.field)
    def bin_of(evt):
        if reader is None:
            return int(bin_of_timestamp(int(evt.timestamp), n_bins, a.burst_ns))
        try:
            v = reader(evt)
        except Exception:
            return -1
        arr = np.asarray(v).reshape(-1) if v is not None else np.array([])
        if not arr.size or not np.issubdtype(arr.dtype, np.number):
            return -1
        return int(binning.digitize([float(arr[0])])[0])
    ref_s = {b: np.zeros(shape, np.uint64) for b in range(n_bins)}
    ref_c = {b: 0 for b in range(n_bins)}
    seg_order, n_cpu, n_no_bin = None, 0, 0
    for evt in run.events():
        n_cpu += 1
        b = bin_of(evt)
        if b < 0:
            n_no_bin += 1                 # no usable scan value: no bin
            continue
        ref_c[b] += 1
        # Private attribute, deliberately: det.raw.raw(evt) returns None for a
        # partial event, and this must mirror the GPU's per-segment presence.
        segs = evt._det_segments.get(key, {})
        if seg_order is None and segs:
            seg_order = sorted(int(x) for x in segs)       # canonical dense order
        for seg_id, seg in segs.items():
            ref_s[b][seg_order.index(int(seg_id))] += seg.raw.reshape(shape[1:]).astype(np.uint64)
    return ref_s, ref_c, n_cpu, n_no_bin


def merge(a):
    out = Path(a.out)
    metas = [json.loads(p.read_text()) for p in sorted(out.glob("fly.rank*.json"))]
    if not metas:
        sys.exit("no fly.rank*.json")
    # Every record must be run level (begin_ts None).  A max_events-capped run
    # never reaches EndRun, so its records are truncated; an uncapped run must
    # be complete.  Several records per bin are normal (the reducer's host cap
    # delivers partials early, final=False); they are ADDED by key.
    import time as _time
    t_merge = _time.perf_counter()
    sums, counts, run_level, events = {}, {}, True, []
    partials = {}
    for m in metas:
        z = np.load(out / f"fly.rank{m['rank']}.npz")
        events += m["events"]
        for i, rec in enumerate(m["records"]):
            run_level &= rec["begin_ts"] is None
            k = rec["key"]
            partials[k] = partials.get(k, 0) + 1
            s, c = z[f"sums_{i}"], z[f"counts_{i}"]
            sums[k] = s.astype(np.uint64) if k not in sums else sums[k] + s
            counts[k] = c.astype(np.uint64) if k not in counts else counts[k] + c
    t_merge = _time.perf_counter() - t_merge
    dup = len(events) - len(set(events))
    n_bins = a.bins
    shape = next(iter(sums.values())).shape
    ref_s, ref_c, n_cpu, n_no_bin = reference(a, shape, n_bins)

    bad = []
    for b in range(n_bins):
        g_s, g_c = sums.get(b), counts.get(b)
        if g_c is None and ref_c[b] == 0:
            continue                       # untouched bin: not emitted, correctly
        same_c = g_c is not None and int(g_c.reshape(-1)[0]) == ref_c[b]
        same_s = g_s is not None and np.array_equal(g_s, ref_s[b])
        if not (same_c and same_s):
            bad.append((b, ref_c[b], None if g_c is None else int(g_c.reshape(-1)[0]), same_s))
    finals = [rec for m in metas for rec in m["records"] if rec["final"]]
    want_trunc = bool(a.events)
    flags_ok = all(rec["truncated"] == want_trunc and rec["complete"] == (not want_trunc)
                   for rec in finals)
    # Each rank emits a final record for every bin ITS streams touched (not
    # every bin): at most one final per bin per rank.
    n_final = {}
    for m in metas:
        for rec in m["records"]:
            if rec["final"]:
                n_final[rec["key"]] = n_final.get(rec["key"], 0) + 1
    finals_ok = all(1 <= v <= len(metas) for v in n_final.values()) and \
        set(n_final) == {b for b in range(n_bins) if ref_c[b]}
    gpu_merged = all(m.get("mode") == "legate" and m.get("declared") for m in metas)
    if gpu_merged:
        # GPU-merged: every key arrives exactly ONCE across all ranks, final,
        # and nothing else (no partials, no per-rank copies).
        all_recs = [rec for m in metas for rec in m["records"]]
        keys = [rec["key"] for rec in all_recs]
        finals_ok = (len(keys) == len(set(keys)) and all(rec["final"] for rec in all_recs)
                     and set(keys) == {b for b in range(n_bins) if ref_c[b]})
    # Every event seen must be either binned or explicitly unbinned: a -1 from
    # a missing or out-of-range scan value is a real outcome, not a loss.
    accounted = sum(ref_c.values()) + n_no_bin
    ok = (not bad and dup == 0 and len(events) == n_cpu == accounted and run_level
          and flags_ok and finals_ok)
    print(f"FLY_MERGE ranks={len(metas)} gpu_events={len(events)} cpu_events={n_cpu} "
          f"duplicates={dup} bins={n_bins} run_level={run_level} "
          f"truncated_as_expected={flags_ok} (capped={want_trunc}) "
          f"finals_ok={finals_ok} gpu_merged={gpu_merged} "
          f"counts(ref)={[ref_c[b] for b in range(min(n_bins, 8))]} "
          f"no_bin={n_no_bin}", flush=True)
    st = [m.get("stats", {}) for m in metas]
    tm = [m.get("timing") for m in metas if m.get("timing")]
    if tm:
        tw = max(x["timed"] for x in tm)
        ww = max(x["wall"] for x in tm)
        print(f"FLY_RATE ranks={len(tm)} timed_kHz={sum(x['timed_n'] for x in tm) / tw / 1e3 if tw else 0:.3f} "
              f"e2e_kHz={sum(x['n'] for x in tm) / ww / 1e3 if ww else 0:.3f} "
              f"slowest_wall={ww:.1f}s", flush=True)
    print(f"FLY_STATS burst_ns={a.burst_ns} cache_slots={a.cache_slots} "
          f"partials_per_bin={dict(sorted(partials.items()))} "
          f"mean={sum(partials.values()) / max(1, len(partials)):.2f} "
          f"records={sum(partials.values())} host_merge={t_merge * 1e3:.0f}ms "
          f"evictions={sum(x.get('evictions', 0) for x in st)} "
          f"runs/batch={sum(x.get('runs', 0) for x in st) / max(1, sum(x.get('batches', 0) for x in st)):.2f}",
          flush=True)
    if bad:
        print(f"FLY_MERGE mismatched bins (bin, cpu_count, gpu_count, sums_equal): {bad[:8]}",
              flush=True)
    print("FLY_BIN_PASS" if ok else "FLY_BIN_FAIL", flush=True)
    sys.exit(0 if ok else 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("gpu", "merge"))
    p.add_argument("--out", required=True)
    p.add_argument("--bins", type=int, default=8)
    p.add_argument("--events", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=20)
    p.add_argument("--burst-ns", type=int, default=0,
                   help="0: uniform random bins; >0: events in the same burst_ns window "
                        "share a bin (bursty).  r77 is ~8.4e6 per event")
    p.add_argument("--dir", default=None, help="xtc directory (e.g. a staged local copy)")
    p.add_argument("--bin-detector", default=None,
                   help="bin on a real CPU detector field instead of the timestamp "
                        "hash, e.g. --bin-detector gasdet --bin-field raw.f11ENRC")
    p.add_argument("--bin-field", default="raw.f11ENRC")
    p.add_argument("--bin-lo", type=float, default=0.90)
    p.add_argument("--bin-hi", type=float, default=1.60)
    p.add_argument("--ref-cache", default=None, help="npz to reuse the CPU reference across runs")
    p.add_argument("--declared", action="store_true",
                   help="declare the cube with psana.gpu.Aggregate (LegateDataSource then "
                        "merges run-level records on the GPUs; other modes unchanged)")
    p.add_argument("--bulk", choices=("on", "off"), default=None,
                   help="gpu_bulk_read (default: the DataSource default, on)")
    p.add_argument("--warmup", type=int, default=20,
                   help="events per worker rank excluded from the timed rate")
    p.add_argument("--cache-slots", type=int, default=0,
                   help="0: dense bank of every bin; k: k-slot resident-bin cache")
    a = p.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (gpu if a.stage == "gpu" else merge)(a)


if __name__ == "__main__":
    main()
