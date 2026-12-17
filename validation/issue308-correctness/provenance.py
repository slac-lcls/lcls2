"""Verify the reused installation and record the actual test dependencies."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

source = Path(os.environ["ISSUE308_TEST_SOURCE"])
prefix = Path(os.environ["ISSUE308_INSTALL"])
manifest = json.loads((prefix.parents[1] / "B-build-manifest.json").read_text())
site = Path(manifest["site_packages"])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == "8a560b9f03f2afc8b75254ce96500390b5f35a4e"
for name, expected in manifest["files"].items():
    assert sha(site / name) == expected, name
assert sha(prefix / "activate.sh") == manifest["activation_sha256"]
# All compiled/native inputs must still match the build revision. Only tests,
# documentation and separate experiment/diagnostic scripts changed since then.
changed = subprocess.check_output(["git", "-C", str(source), "diff", "--name-only", manifest["revision"], "HEAD"], text=True).splitlines()
allowed = ("validation/", "psana/psana/tests/", "psana/psana/gpu/docs/", "psana/psana/gpu/scripts/issue308_kvikio/")
assert all(p.startswith(allowed) or p == "psana/psana/gpu/README.md" for p in changed), changed
import psana
import psana.gpu.gpu_events
import psana.gpu.gpu_stream
import cupy
import kvikio
from mpi4py import MPI
assert Path(psana.__file__).is_relative_to(site)
assert Path(kvikio.__file__).is_relative_to(Path('/sdf/home/m/monarin/.local/lib/python3.9/site-packages/kvikio'))
assert cupy.arange(4).sum().item() == 6
print(json.dumps(dict(source=str(source), revision="8a560b9f03f2afc8b75254ce96500390b5f35a4e", build_revision=manifest['revision'], install=str(prefix), verified_install_files=len(manifest['files']), python=sys.executable, psana=psana.__file__, cupy=cupy.__version__, kvikio=kvikio.__version__, kvikio_path=kvikio.__file__, mpi=MPI.Get_library_version(), devices=cupy.cuda.runtime.getDeviceCount()), indent=2))
