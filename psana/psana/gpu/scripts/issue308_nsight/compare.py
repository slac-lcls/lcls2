"""Source each independent A/B installation and profile the identical script."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


REVISIONS = {
    'A': '0db67084677502afd81e6e2b0eb8809106d8a8cf',
    'B': '0df637d1cfd24fdd40307394b27ca716c6bf548c',
}


def load_builds(pair):
    manifests = {}
    for arm, revision in REVISIONS.items():
        manifest_path = pair / f'{arm}-build-manifest.json'
        manifest = json.loads(manifest_path.read_text())
        if (manifest['revision'] != revision or manifest['arm'] != arm or
                manifest['expected_null_barrier'] != (arm == 'A')):
            raise RuntimeError(f'{arm}: build manifest does not match pinned arm')
        activation = Path(manifest['activation'])
        if hashlib.sha256(activation.read_bytes()).hexdigest() != manifest['activation_sha256']:
            raise RuntimeError(f'{arm}: activation script changed since build')
        manifests[arm] = manifest
    if Path(manifests['A']['install']).resolve() == Path(manifests['B']['install']).resolve():
        raise RuntimeError('A and B must have separate installations')
    for key in ('build_options', 'compiler', 'cxx_compiler', 'conda_prefix',
                'python_realpath', 'python_version', 'build_command', 'fixture_origin_blob'):
        left, right = manifests['A'][key], manifests['B'][key]
        if key == 'build_options':  # Meson option-list ordering is not stable.
            left = sorted(json.dumps(item, sort_keys=True) for item in left)
            right = sorted(json.dumps(item, sort_keys=True) for item in right)
        if left != right:
            raise RuntimeError(f'build parity mismatch: {key}')
    for arm, manifest in manifests.items():
        if manifest['source_status_before'] or manifest['source_status_after']:
            raise RuntimeError(f'{arm}: source was not clean during build')
    return manifests


def verify_cases(cases):
    for key in ('harness_sha256', 'fixture_sha256'):
        assert cases['A'][key] == cases['B'][key], key
    assert cases['A']['imports'].keys() == cases['B']['imports'].keys()
    for name, entry in cases['A']['imports'].items():
        # Native binaries are independently compiled; paths/debug data may differ.
        if name != 'psana.gpu.gpu_stream' and entry['path'].endswith('.py'):
            assert entry['sha256'] == cases['B']['imports'][name]['sha256'], name
    assert (cases['A']['imports']['psana.gpu.gpu_stream']['sha256'] !=
            cases['B']['imports']['psana.gpu.gpu_stream']['sha256'])
    assert cases['A']['native_imports'].keys() == cases['B']['native_imports'].keys()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--builds', type=Path, required=True, help='directory created by build_pair.sh')
    p.add_argument('--output', type=Path, required=True, help='new directory; never overwritten')
    p.add_argument('--prepare-only', action='store_true', help='source and verify both installations without a GPU')
    p.add_argument('--order', choices=('AB', 'BA'), default='AB')
    p.add_argument('--pairs', type=int, default=3)
    p.add_argument('--slot-ms', type=float, default=40)
    p.add_argument('--background-ms', type=float, default=150)
    a = p.parse_args()
    if not (1 <= a.pairs <= 20 and 0 < a.slot_ms < a.background_ms <= 1000):
        p.error('require 1..20 pairs and 0 < slot-ms < background-ms <= 1000')
    builds = a.builds.resolve()
    manifests = load_builds(builds)
    output = a.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    nsys_version = None if a.prepare_only else subprocess.check_output(
        ['nsys', '--version'], text=True).strip()
    probe = Path(__file__).with_name('probe.py').resolve()
    commands, cases = {}, {}
    environment = dict(os.environ, PS_PARALLEL='none', MPICH_GPU_SUPPORT_ENABLED='0',
                       PYTHONPATH='', PYTHONNOUSERSITE='1',
                       CUPY_CUDA_PER_THREAD_DEFAULT_STREAM='0', CUDA_LAUNCH_BLOCKING='0')
    for arm in a.order:
        manifest = manifests[arm]
        # Activation prepends its own lib/bin; retain only fixed dependency roots.
        environment['PATH'] = str(Path(manifest['python']).parent) + os.pathsep + os.pathsep.join(
            entry for entry in os.environ.get('PATH', '').split(os.pathsep)
            if entry and not entry.rstrip('/').endswith('/install_psana/bin'))
        dependency_libs = [str(Path(manifest['conda_prefix']) / 'lib')]
        cuda_home = os.environ.get('CUDA_HOME')
        if cuda_home:
            dependency_libs += [str(Path(cuda_home) / suffix) for suffix in
                                ('lib64', 'targets/x86_64-linux/lib')
                                if (Path(cuda_home) / suffix).is_dir()]
        environment['LD_LIBRARY_PATH'] = os.pathsep.join(dependency_libs)
        (output / f'{arm}-build-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        result_path = output / f'{arm}.json'
        command = [manifest['python'], str(probe),
                   '--manifest', str(output / f'{arm}-build-manifest.json'),
                   '--output', str(result_path), '--pairs', str(a.pairs),
                   '--slot-ms', str(a.slot_ms), '--background-ms', str(a.background_ms)]
        if a.prepare_only:
            command.append('--imports-only')
        else:
            command = ['nsys', 'profile', '--trace=cuda,nvtx,osrt', '--sample=none',
                       '--cpuctxsw=none', '--capture-range=cudaProfilerApi',
                       '--capture-range-end=stop', '-o', str(output / arm)] + command
        # Positional arguments preserve paths literally; each arm gets a fresh shell.
        command = ['bash', '--noprofile', '--norc', '-c',
                   'set -e; source "$1"; shift; exec "$@"', 'issue308',
                   manifest['activation']] + command
        commands[arm] = command
        (output / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
        print('SOURCE', arm, manifest['activation'], flush=True)
        with (output / f'{arm}.log').open('w') as log:
            subprocess.run(command, env=environment, cwd=output, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        cases[arm] = json.loads(result_path.read_text())
        assert cases[arm]['revision'] == REVISIONS[arm]
        if not a.prepare_only:
            assert cases[arm]['correctness_passed']
            assert (output / f'{arm}.nsys-rep').is_file(), 'Nsight report missing'
    verify_cases(cases)
    summary = dict(prepared=True, profiled=not a.prepare_only, order=a.order,
                   revisions=REVISIONS, installs={arm: m['install'] for arm, m in manifests.items()},
                   nsys_version=nsys_version, timeline_verdict='uninspected; see README criteria',
                   observations={arm: case['pairs'] for arm, case in cases.items()})
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
