"""One-off Meson install check for PR364; no native build or installed-runtime edits."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

EXCLUDED = ('gpu/scripts/performance', 'gpu/docs/performance/templates',
            'gpu/docs/performance/toolkit-migration')


def install_block(text):
    start = text.index("install_subdir(\n  'psana',")
    end = text.index('\n)\n', start) + 3
    return text[start:end]


def inventory(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', type=Path, required=True)
    parser.add_argument('--meson', required=True)
    parser.add_argument('--scratch', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    repo = args.repository.resolve()
    old = subprocess.check_output(['git', '-C', str(repo), 'show',
          '8c928503a97f4d916426bcb6d882b3ff7c442747:psana/meson.build'], text=True)
    blocks = {'before': install_block(old),
              'after': install_block((repo / 'psana/meson.build').read_text())}
    args.scratch.mkdir(parents=True, exist_ok=True)
    results = {}
    with tempfile.TemporaryDirectory(prefix='pr364-install-', dir=args.scratch) as folder:
        root = Path(folder)
        for label, block in blocks.items():
            source, build, prefix = (root / (label + '-' + suffix) for suffix in ('source', 'build', 'install'))
            source.mkdir()
            (source / 'psana').symlink_to(repo / 'psana/psana', target_is_directory=True)
            # The real source tree and verbatim install_subdir statement are used.
            # There are no language/compiler targets in this isolated project.
            (source / 'meson.build').write_text("project('pr364-install-check')\n"
                "py = import('python').find_installation(pure: false)\n" + block)
            for command in ([args.meson, 'setup', str(build), str(source), '--prefix', str(prefix),
                             '-Dpython.bytecompile=-1'],
                            [args.meson, 'install', '-C', str(build), '--no-rebuild']):
                completed = subprocess.run(command, text=True, capture_output=True)
                if completed.returncode:
                    raise RuntimeError(completed.stdout + completed.stderr)
            packages = list(prefix.glob('**/site-packages/psana'))
            assert len(packages) == 1, packages
            results[label] = inventory(packages[0])
        before, after = results['before'], results['after']
        expected_removed = {p for p in before if any(p.startswith(x + '/') for x in EXCLUDED)}
        assert all(any(p.startswith(x + '/') for p in expected_removed) for x in EXCLUDED)
        assert set(before) - set(after) == expected_removed
        assert not set(after) - set(before)
        assert all(before[p] == sha for p, sha in after.items())
        for path in ('gpu/gpu_events.py', 'gpu/gpu_kvikio_read.py', 'psexp/transitionid.py',
                     'gpu/scripts/jf_scaling/README.md', 'gpu/docs/performance/read_staging.md'):
            assert path in after, path
        result = {'status': 'pass', 'meson_version': subprocess.check_output([args.meson, '--version'], text=True).strip(),
                  'before_files': len(before), 'after_files': len(after),
                  'removed_by_directory': {x: sum(p.startswith(x + '/') for p in expected_removed) for x in EXCLUDED},
                  'all_retained_bytes_identical': True, 'added_installed_files': 0,
                  'install_block_sha256': {k: hashlib.sha256(v.encode()).hexdigest() for k, v in blocks.items()},
                  'removed_files': sorted(expected_removed),
                  'scope': 'Actual Meson install_subdir execution against the full Python source tree in a temporary prefix; no native build or wheel build.'}
        args.output.write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps({k: v for k, v in result.items() if k != 'removed_files'}, indent=2))


if __name__ == '__main__':
    main()
