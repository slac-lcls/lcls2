"""Seal a clean, independently built psana installation for the A/B probe."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkout', type=Path, required=True)
    p.add_argument('--revision', required=True)
    p.add_argument('--arm', choices=('A', 'B'), required=True)
    a = p.parse_args()
    checkout = a.checkout.resolve()
    def git(*args):
        return subprocess.check_output(['git', '-C', str(checkout), *args], text=True).strip()
    if git('rev-parse', 'HEAD') != a.revision or git('status', '--porcelain'):
        raise RuntimeError('build checkout must be clean at the pinned revision')
    version = f'python{sys.version_info.major}.{sys.version_info.minor}'
    install = checkout / 'install_psana'
    site = install / 'lib' / version / 'site-packages'
    tracked = set(git('ls-tree', '-r', '--name-only', 'HEAD', 'psana/psana').splitlines())
    files = {}
    for path in sorted((site / 'psana').rglob('*')):
        if path.suffix not in ('.py', '.so'):
            continue
        relative = path.relative_to(site)
        if path.suffix == '.py':
            source_relative = Path('psana') / relative
            source = checkout / source_relative
            if str(source_relative) not in tracked or source.read_bytes() != path.read_bytes():
                raise RuntimeError(f'installed Python differs from pinned source: {relative}')
        files[str(relative)] = digest(path)
    if 'psana/__init__.py' not in files or not any(name.endswith('.so') for name in files):
        raise RuntimeError('incomplete Python/native installation')
    activation = install / 'activate.sh'
    shared = {str(path.resolve().relative_to(install)): digest(path.resolve())
              for path in (install / 'lib').glob('*.so*') if path.is_file()}
    options = json.loads((checkout / 'builddir_psana/meson-info/intro-buildoptions.json').read_text())
    # Only the location of the independently built checkout is normalized.
    options = json.loads(json.dumps(options).replace(str(checkout), '<checkout>'))
    fixture_blob = git('rev-parse', 'HEAD:psana/psana/tests/gpu/integration/test_batched_gather.py')
    manifest = dict(arm=a.arm, revision=a.revision, checkout=str(checkout),
        install=str(install), site_packages=str(site), activation=str(activation),
        activation_sha256=digest(activation), expected_null_barrier=a.arm == 'A',
        python=sys.executable, python_version=sys.version, files=files,
        compiler=subprocess.check_output([os.environ.get('CC', 'cc'), '--version'], text=True),
        cxx_compiler=subprocess.check_output([os.environ.get('CXX', 'c++'), '--version'], text=True),
        conda_prefix=os.environ.get('CONDA_PREFIX'), python_realpath=str(Path(sys.executable).resolve()),
        build_options=options, shared_libraries=shared, fixture_origin_blob=fixture_blob,
        source_status_before=(checkout.parent / f'{a.arm}-status-before.txt').read_text(),
        source_status_after=(checkout.parent / f'{a.arm}-status-after.txt').read_text(),
        build_command='./build_psana.sh -j 8 -t debugoptimized')
    (checkout.parent / f'{a.arm}-build-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(a.arm, a.revision, site, len(files), 'verified installed files')


if __name__ == '__main__':
    main()
