"""Run the isolated installed package; add source only for uninstalled tests."""
import os
import sys
from pathlib import Path
repo = Path(os.environ['ISSUE308_SOURCE']).resolve()
prefix = repo / 'install_psana/lib/python3.9/site-packages'
sys.path.insert(0, str(prefix))
import psana
psana.__path__.append(str(repo / 'psana/psana'))  # psana.tests is not installed
import psana.gpu.gpu_events as events
import psana.gpu.gpu_stream as streams
print('Installed psana:', psana.__file__)
print('Installed manager:', events.__file__)
print('Installed pool:', streams.__file__)
assert Path(events.__file__).is_relative_to(prefix)
assert Path(streams.__file__).is_relative_to(prefix)
import pytest
raise SystemExit(pytest.main(sys.argv[1:]))
