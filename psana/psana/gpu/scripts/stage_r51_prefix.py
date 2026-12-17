"""Stage a private node-local copy of mfx100848724 r51 for N events, and set its
page-cache state.

The shared data mount (WekaFS) ignores POSIX_FADV_DONTNEED for pages a user
does not own, so cold/warm cannot be controlled there.  This copies the SMD
files whole and each bigdata file only up to the byte extent the first N L1
events need (read from the SMD offsets, the same source the reader uses),
then evicts (cold) or reads (warm) exactly that extent.  Same method as the
branch's jf_scaling / feespec_bulk_benchmark harnesses.

  python stage_r51_prefix.py stage  --dest /lscratch/$USER/r51 --events 2000
  python stage_r51_prefix.py cold   --dest /lscratch/$USER/r51
  python stage_r51_prefix.py warm   --dest /lscratch/$USER/r51
  python stage_r51_prefix.py report --dest /lscratch/$USER/r51
"""
import argparse
import ctypes
import json
import os
import shutil
import sys
from pathlib import Path

SRC = Path("/sdf/data/lcls/ds/prj/public01/xtc")
RUN = os.environ.get("STAGE_RUN", "mfx100848724-r0051")   # e.g. mfx100852324-r0077
N_STREAMS = 10
CHUNK = 64 << 20


def extents(n_events):
    """Byte extent of each bigdata stream read by the first n L1 events."""
    from psana.dgram import Dgram
    from psana.psexp import TransitionId
    out = {}
    for s in range(N_STREAMS):
        smd = SRC / "smalldata" / f"{RUN}-s{s:03d}-c000.smd.xtc2"
        fd = os.open(smd, os.O_RDONLY)
        try:
            cfg = Dgram(file_descriptor=fd)
            n, end = 0, 0
            while n < n_events:
                try:
                    dg = Dgram(config=cfg)
                except Exception:
                    break
                if dg.service() != TransitionId.L1Accept:
                    continue
                n += 1
                if hasattr(dg, "smdinfo"):
                    o = dg.smdinfo[0].offsetAlg
                    end = max(end, int(o.intOffset) + int(o.intDgramSize))
            out[f"{RUN}-s{s:03d}-c000.xtc2"] = end
        finally:
            os.close(fd)
    return out


def residency(path, length):
    """Fraction of [0, length) resident in the page cache (mincore on an mmap)."""
    if length == 0:
        return 1.0
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                          ctypes.c_int, ctypes.c_long]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    page = os.sysconf("SC_PAGE_SIZE")
    PROT_READ, MAP_SHARED = 1, 1
    resident = total = 0
    fd = os.open(path, os.O_RDONLY)
    try:
        off = 0
        while off < length:
            n = min(1 << 30, length - off)
            addr = libc.mmap(None, n, PROT_READ, MAP_SHARED, fd, off)
            if addr in (None, ctypes.c_void_p(-1).value):
                raise OSError(ctypes.get_errno(), "mmap failed")
            try:
                npages = (n + page - 1) // page
                vec = (ctypes.c_ubyte * npages)()
                if libc.mincore(addr, n, vec) != 0:
                    raise OSError(ctypes.get_errno(), "mincore failed")
                resident += sum(1 for v in vec if v & 1)
                total += npages
            finally:
                libc.munmap(addr, n)
            off += n
    finally:
        os.close(fd)
    return resident / total


def manifest_path(dest):
    return Path(dest) / "stage.json"


def stage(dest, n_events):
    dest = Path(dest)
    (dest / "smalldata").mkdir(parents=True, exist_ok=True)
    ext = extents(n_events)
    need = sum(ext.values()) + sum((SRC / "smalldata" / f"{RUN}-s{s:03d}-c000.smd.xtc2")
                                   .stat().st_size for s in range(N_STREAMS))
    free = shutil.disk_usage(dest).free
    if free < need + (10 << 30):
        raise SystemExit(f"not enough local space: need {need/1e9:.1f} GB, free {free/1e9:.1f} GB")
    for s in range(N_STREAMS):
        name = f"{RUN}-s{s:03d}-c000.smd.xtc2"
        shutil.copy2(SRC / "smalldata" / name, dest / "smalldata" / name)
    for name, length in ext.items():
        # Copy the prefix; keep the full apparent size (sparse tail) so
        # offsets stay valid and nothing reads past the prefix anyway.
        size = (SRC / name).stat().st_size
        with open(SRC / name, "rb", buffering=0) as src, open(dest / name, "wb") as dst:
            left = length
            while left:
                buf = src.read(min(CHUNK, left))
                if not buf:
                    raise RuntimeError(f"short read {name}")
                dst.write(buf)
                left -= len(buf)
            dst.truncate(size)
    manifest_path(dest).write_text(json.dumps(dict(events=n_events, extents=ext,
                                                   source=str(SRC), run=RUN)))
    print(f"STAGED {sum(ext.values())/1e9:.1f} GB bigdata prefix for {n_events} events -> {dest}")


def set_cache(dest, mode):
    dest = Path(dest)
    ext = json.loads(manifest_path(dest).read_text())["extents"]
    files = [(dest / n, l) for n, l in ext.items()]
    files += [(p, p.stat().st_size) for p in sorted((dest / "smalldata").iterdir())]
    for path, length in files:
        fd = os.open(path, os.O_RDONLY)
        try:
            if mode == "cold":
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            else:
                left, off = length, 0
                while left:
                    n = len(os.pread(fd, min(CHUNK, left), off))
                    if not n:
                        break
                    left -= n
                    off += n
        finally:
            os.close(fd)
    report(dest, tag=mode)


def report(dest, tag="report"):
    dest = Path(dest)
    ext = json.loads(manifest_path(dest).read_text())["extents"]
    tot = res = 0
    for n, l in ext.items():
        if l:
            r = residency(dest / n, l)
            tot += l
            res += r * l
    frac = res / tot if tot else 1.0
    print(f"CACHE_{tag.upper()} resident={frac*100:.2f}% of {tot/1e9:.1f} GB", flush=True)
    return frac


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("stage", "cold", "warm", "report", "remove"))
    p.add_argument("--dest", required=True)
    p.add_argument("--events", type=int, default=2000)
    a = p.parse_args()
    if a.action == "stage":
        stage(a.dest, a.events)
    elif a.action in ("cold", "warm"):
        set_cache(a.dest, a.action)
        frac = report(a.dest, tag=a.action + "_check")
        if (a.action == "cold" and frac > 0.01) or (a.action == "warm" and frac < 0.99):
            sys.exit(f"cache state not reached: {a.action} resident={frac:.4f}")
    elif a.action == "report":
        report(a.dest)
    else:
        assert str(a.dest).startswith("/lscratch/")
        shutil.rmtree(a.dest)


if __name__ == "__main__":
    main()
