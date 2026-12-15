"""Test isolated Python source with explicitly reported existing native extensions.

This is not an installed-package or MPI acceptance test.
"""
import os
import sys
import types
from pathlib import Path
repo = Path(os.environ['ISSUE308_SOURCE']).resolve()
native = repo / 'install_psana/lib/python3.9/site-packages'
sys.path.insert(0, str(native))
package = types.ModuleType('psana')
package.__path__ = [str(repo / 'psana/psana'), str(native / 'psana')]
sys.modules['psana'] = package
os.environ.setdefault('PS_PARALLEL', 'none')
import pytest
import psana.gpu.gpu_events as events
import psana.gpu.gpu_stream as streams
print('Python:', sys.executable, sys.version)
print('Manager:', events.__file__)
print('Pool:', streams.__file__)
print('Native fallback:', native)
raise SystemExit(pytest.main(sys.argv[1:]))
