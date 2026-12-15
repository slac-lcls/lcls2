"""Run unchanged SDF-path tests against the staged copy of the same run on NERSC."""
import os
from pathlib import Path
import runpy
import sys

repo = Path(os.environ['ISSUE308_SOURCE']).resolve()
sys.path.insert(0, str(repo / 'install_psana/lib/python3.9/site-packages'))
import psana

original = psana.DataSource
old_dir = '/sdf/data/lcls/ds/prj/public01/xtc'
staged_dir = '/pscratch/sd/p/psdatmgr/psdm/mfx/mfx100848724/xtc'
assert Path(staged_dir, 'smalldata/mfx100848724-r0051-s000-c000.smd.xtc2').is_file()


def staged_datasource(*args, **kwargs):
    if kwargs.get('dir') == old_dir:
        assert kwargs.get('exp') == 'mfx100848724' and kwargs.get('run') == 51
        assert 0 < kwargs.get('max_events', 0) <= 7
        kwargs['dir'] = staged_dir
        print('Site adapter: mfx100848724 run 51 directory ->', staged_dir, flush=True)
    return original(*args, **kwargs)


psana.DataSource = staged_datasource
runpy.run_path(str(repo / 'validation/issue308-stage1/run_installed_tests.py'),
               run_name='__main__')
