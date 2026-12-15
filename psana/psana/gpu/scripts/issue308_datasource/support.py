"""Reuse installed-build validation helpers without importing psana source code."""
import hashlib
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEGACY = HERE.with_name('issue308_nsight')


def load_helper(name):
    spec = importlib.util.spec_from_file_location('issue308_shared_'+name, LEGACY/(name+'.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


provenance = load_helper('probe')
comparison = load_helper('compare')
imported_sources = provenance.imported_sources
loaded_native_objects = provenance.loaded_native_objects
load_builds = comparison.load_builds
REVISIONS = comparison.REVISIONS


def support_hash():
    digest = hashlib.sha256()
    for path in (Path(__file__), LEGACY/'probe.py', LEGACY/'compare.py'):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def verify_cases(cases):
    # Reuse the same parity checks; shared support replaces the synthetic fixture.
    comparison.verify_cases({arm:dict(case, fixture_sha256=case['support_sha256'])
                             for arm,case in cases.items()})
    for key in ('config_sha256','reference_sha256'):
        assert cases['A'][key] == cases['B'][key], key
