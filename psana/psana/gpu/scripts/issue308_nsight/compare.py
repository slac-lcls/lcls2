"""Prepare frozen A/B sources, then profile the same probe in separate processes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


REVISIONS = {
    'A': '0db67084677502afd81e6e2b0eb8809106d8a8cf',
    'B': '0df637d1cfd24fdd40307394b27ca716c6bf548c',
}


def snapshot(repo, revision, target, arm):
    target.mkdir()
    archive = target / 'source.tar'
    with archive.open('wb') as output:
        subprocess.run(['git', '-C', str(repo), 'archive', revision, 'psana/psana'],
                       stdout=output, check=True)
    subprocess.run(['tar', '-xf', str(archive), '-C', str(target)], check=True)
    archive.unlink()
    files = {str(path.relative_to(target)): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in sorted((target / 'psana/psana').rglob('*')) if path.is_file()}
    manifest = dict(revision=revision, files=files, expected_null_barrier=arm == 'A')
    (target / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[5])
    p.add_argument('--native', type=Path,
                   help='existing compatible site-packages prefix (default: repo install_psana)')
    p.add_argument('--output', type=Path, required=True, help='new directory; never overwritten')
    p.add_argument('--prepare-only', action='store_true', help='snapshot and validate imports without a GPU')
    p.add_argument('--order', choices=('AB', 'BA'), default='AB')
    p.add_argument('--pairs', type=int, default=3)
    p.add_argument('--slot-ms', type=float, default=40)
    p.add_argument('--background-ms', type=float, default=150)
    a = p.parse_args()
    if not (1 <= a.pairs <= 20 and 0 < a.slot_ms < a.background_ms <= 1000):
        p.error('require 1..20 pairs and 0 < slot-ms < background-ms <= 1000')
    repo = a.repo.resolve()
    native = (a.native or repo / 'install_psana/lib/python3.9/site-packages').resolve()
    if not (native / 'psana').is_dir():
        p.error(f'native psana prefix missing: {native}')
    output = a.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    nsys_version = None if a.prepare_only else subprocess.check_output(
        ['nsys', '--version'], text=True).strip()
    probe = Path(__file__).with_name('probe.py').resolve()
    manifests = {arm: snapshot(repo, revision, output / arm, arm)
                 for arm, revision in REVISIONS.items()}
    # The fixture and other runtime modules must match; only gpu_stream.py may
    # differ among production files this probe exercises. Verify loaded imports too.
    fixture = 'psana/psana/tests/gpu/integration/test_batched_gather.py'
    assert manifests['A']['files'][fixture] == manifests['B']['files'][fixture]
    commands, cases = {}, {}
    environment = dict(os.environ, PS_PARALLEL='none', MPICH_GPU_SUPPORT_ENABLED='0',
                       PYTHONPATH='', PYTHONNOUSERSITE='1',
                       CUPY_CUDA_PER_THREAD_DEFAULT_STREAM='0', CUDA_LAUNCH_BLOCKING='0')
    for arm in a.order:
        result_path = output / f'{arm}.json'
        command = [sys.executable, str(probe), '--runtime', str(output / arm),
                   '--native', str(native), '--output', str(result_path),
                   '--pairs', str(a.pairs), '--slot-ms', str(a.slot_ms),
                   '--background-ms', str(a.background_ms)]
        if a.prepare_only:
            command.append('--imports-only')
        else:
            command = ['nsys', 'profile', '--trace=cuda,nvtx,osrt', '--sample=none',
                       '--cpuctxsw=none', '--capture-range=cudaProfilerApi',
                       '--capture-range-end=stop', '-o', str(output / arm)] + command
        commands[arm] = command
        (output / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
        print('RUN', arm, REVISIONS[arm], flush=True)
        with (output / f'{arm}.log').open('w') as log:
            subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
        cases[arm] = json.loads(result_path.read_text())
        assert cases[arm]['revision'] == REVISIONS[arm]
        if not a.prepare_only:
            assert cases[arm]['correctness_passed']
            assert (output / f'{arm}.nsys-rep').is_file(), 'Nsight report missing'
    assert cases['A']['harness_sha256'] == cases['B']['harness_sha256']
    assert cases['A']['imports'].keys() == cases['B']['imports'].keys()
    for name, entry in cases['A']['imports'].items():
        if name != 'psana.gpu.gpu_stream':
            assert entry['sha256'] == cases['B']['imports'][name]['sha256'], name
    assert (cases['A']['imports']['psana.gpu.gpu_stream']['sha256'] !=
            cases['B']['imports']['psana.gpu.gpu_stream']['sha256'])
    summary = dict(prepared=True, profiled=not a.prepare_only, order=a.order,
                   revisions=REVISIONS, native=str(native), nsys_version=nsys_version,
                   timeline_verdict='uninspected; see README criteria',
                   observations={arm: case['pairs'] for arm, case in cases.items()})
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
