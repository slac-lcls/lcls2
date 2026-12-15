"""Exercise installed-build provenance failures without a CUDA device."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

repo = Path(__file__).resolve().parents[2]
harness = repo / 'psana/psana/gpu/scripts/issue308_nsight'
pair = Path(sys.argv[1]).resolve()
preflight = Path(sys.argv[2]).resolve()
output = Path(sys.argv[3]).resolve()
output.mkdir(exist_ok=False)
spec = importlib.util.spec_from_file_location('compare', harness / 'compare.py')
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)
manifests = compare.load_builds(pair)
cases = {arm: json.loads((preflight / f'{arm}.json').read_text()) for arm in 'AB'}
compare.verify_cases(cases)
checks = []

def rejected(label, function, message):
    try:
        function()
    except (AssertionError, ValueError, RuntimeError) as error:
        assert message in str(error), (label, str(error))
    else:
        raise AssertionError(f'{label}: accepted invalid state')
    checks.append('PASS: ' + label)

changed = copy.deepcopy(cases)
changed['B']['imports']['psana.datasource']['sha256'] = '0' * 64
rejected('second differing Python module', lambda: compare.verify_cases(changed), 'psana.datasource')

bad_pair = output / 'bad-pair'
bad_pair.mkdir()
for arm in 'AB':
    (bad_pair / f'{arm}-build-manifest.json').write_text(json.dumps(manifests[arm]))
x = copy.deepcopy(manifests['B'])
x['activation'] = manifests['A']['activation']
(bad_pair / 'B-build-manifest.json').write_text(json.dumps(x))
rejected('wrong activation script', lambda: compare.load_builds(bad_pair), 'activation script changed')
x = copy.deepcopy(manifests['B'])
x['build_options'][0]['value'] = 'deliberately mismatched'
(bad_pair / 'B-build-manifest.json').write_text(json.dumps(x))
rejected('different build options', lambda: compare.load_builds(bad_pair), 'build parity mismatch')

# All negative manifests are copies; neither built installation is modified.
def run_probe(label, manifest, activation_arm, expected, foreign_library=None):
    path = output / f'{label}-manifest.json'
    path.write_text(json.dumps(manifest))
    args = [str(harness / 'probe.py'), '--manifest', str(path), '--imports-only',
            '--output', str(output / f'{label}.json')]
    command = [manifest['python']] + args
    if foreign_library:
        code = ('import ctypes,sys,runpy; from pathlib import Path; '
                'ctypes.CDLL(sys.argv[1]); sys.argv=sys.argv[2:]; '
                'sys.path.insert(0,str(Path(sys.argv[0]).parent)); '
                'runpy.run_path(sys.argv[0],run_name="__main__")')
        command = [manifest['python'], '-c', code, foreign_library] + args
    command = ['bash', '--noprofile', '--norc', '-c',
               'set -e; source "$1"; shift; exec "$@"', 'host-negative',
               manifests[activation_arm]['activation']] + command
    environment = dict(os.environ, PYTHONPATH='', PS_PARALLEL='none',
                       PYTHONNOUSERSITE='1', MPICH_GPU_SUPPORT_ENABLED='0',
                       LD_LIBRARY_PATH=str(Path(manifest['conda_prefix']) / 'lib'))
    result = subprocess.run(command, env=environment, cwd=output, capture_output=True, text=True)
    (output / f'{label}.log').write_text(result.stdout + result.stderr)
    assert result.returncode and expected in result.stderr, (label, result.stderr)
    checks.append('PASS: ' + label)

x = copy.deepcopy(manifests['B']); x['expected_null_barrier'] = True
run_probe('wrong-barrier', x, 'B', 'loaded submit barrier does not match')
# Match A's barrier to ensure the B-prefix guard, not the AST guard, rejects A.
run_probe('wrong-prefix', x, 'A', 'is not in the subpath')
x = copy.deepcopy(manifests['B']); x['files']['psana/__init__.py'] = '0' * 64
run_probe('installed-Python-mismatch', x, 'B', 'unverified installed module: psana:')
run_probe('foreign-native-library', manifests['B'], 'B', 'is not in the subpath',
          str(Path(manifests['A']['install']) / 'lib/libxtc.so'))
(output / 'checks.txt').write_text('\n'.join(checks) + '\n')
print('\n'.join(checks))
