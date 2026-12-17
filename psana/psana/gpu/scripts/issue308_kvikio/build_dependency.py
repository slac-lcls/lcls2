"""Rebuild matched KvikIO 24.08.02 extensions; never modify an installed package."""
import argparse
import difflib
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--sources', type=Path, required=True)
    p.add_argument('--cuda-headers', type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    root.mkdir(exist_ok=False)
    source = a.sources.resolve() / 'kvikio'
    import kvikio
    import Cython
    installed = Path(kvikio.__file__).parent.resolve()
    assert kvikio.__version__ == '24.08.02'
    sha = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    assert sha == '6b80a5c609104ae93b20f4e7ac538d9a1ac99933'
    assert not subprocess.check_output(['git', '-C', str(source), 'status', '--porcelain'], text=True).strip()
    for name in ('libkvikio.pyx', 'kvikio_cxx_api.pxd', 'arr.pxd'):
        assert (source/'python/kvikio/kvikio/_lib'/name).read_bytes() == (installed/'_lib'/name).read_bytes()
    before = {str(f.relative_to(installed)): digest(f) for f in installed.rglob('*')
              if f.is_file() and '__pycache__' not in f.parts}
    metadata = dict(source_commit=sha, source=str(source), python=sys.version,
                    cython=Cython.__version__, installed=str(installed), original_files=before,
                    compiler=subprocess.check_output(['g++', '--version'], text=True), commands=[], variants={})
    def run(cmd):
        metadata['commands'].append(cmd)
        subprocess.run(cmd, check=True)
    generated = root/'libkvikio.cpp'
    run([sys.executable, '-m', 'cython', '--cplus', '-3', '-I', str(source/'python/kvikio'),
         '-o', str(generated), str(source/'python/kvikio/kvikio/_lib/libkvikio.pyx')])
    native = 'libkvikio' + sysconfig.get_config_var('EXT_SUFFIX')
    for arm in ('B', 'C'):
        overlay = root/arm
        shutil.copytree(installed, overlay/'kvikio', ignore=shutil.ignore_patterns('__pycache__'))
        (overlay/'kvikio_cu12.libs').symlink_to(installed.parent/'kvikio_cu12.libs', target_is_directory=True)
        include = root/(arm+'-include')
        shutil.copytree(source/'cpp/include', include)
        header = include/'kvikio/posix_io.hpp'
        original = header.read_text()
        needle = 'StreamCreate(&stream, CU_STREAM_DEFAULT)'
        assert original.count(needle) == 1
        if arm == 'C':
            changed = original.replace(needle, 'StreamCreate(&stream, CU_STREAM_NON_BLOCKING)')
            header.write_text(changed)
            (root/'nonblocking-copy.patch').write_text(''.join(difflib.unified_diff(
                original.splitlines(True), changed.splitlines(True),
                fromfile='a/cpp/include/kvikio/posix_io.hpp', tofile='b/cpp/include/kvikio/posix_io.hpp')))
            (overlay/'kvikio/VERSION').write_text('24.08.02+issue308\n')
        includes = [include, a.cuda_headers.resolve(), a.sources/'cufile/nvidia/cufile/include',
                    a.sources/'thread-pool/include', a.sources/'nvtx/c/include',
                    Path(sysconfig.get_paths()['include'])]
        run(['g++', '-std=c++17', '-shared', '-fPIC', '-O3', '-g1', '-pthread',
             '-DKVIKIO_CUDA_FOUND', '-DKVIKIO_CUFILE_FOUND', '-DKVIKIO_CUFILE_BATCH_API_FOUND',
             '-DKVIKIO_CUFILE_STREAM_API_FOUND'] + ['-I'+str(x) for x in includes] +
            [str(generated), '-o', str(overlay/'kvikio/_lib'/native), '-ldl'])
        metadata['variants'][arm] = dict(overlay=str(overlay), stream_flag=arm == 'C',
            files={str(f.relative_to(overlay)): digest(f) for f in (overlay/'kvikio').rglob('*')
                   if f.is_file() and '__pycache__' not in f.parts})
    b, c = (metadata['variants'][x]['files'] for x in ('B','C'))
    assert b.keys() == c.keys()
    assert {f for f in b if b[f] != c[f]} == {'kvikio/VERSION', 'kvikio/_lib/'+native}
    assert before == {f: digest(installed/f) for f in before}
    metadata['headers'] = {str(f): digest(f) for path in [source/'cpp/include', *includes[1:5]]
                           for f in path.rglob('*') if f.is_file()}
    (root/'build.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print('Built matched B/C dependency packages', root)


if __name__ == '__main__':
    main()
