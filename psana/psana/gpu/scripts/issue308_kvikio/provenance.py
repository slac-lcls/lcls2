import hashlib
import json
import os
from pathlib import Path


def dependency():
    import kvikio
    import kvikio._lib.libkvikio as native
    build = json.loads(Path(os.environ['ISSUE308_DEPENDENCY_MANIFEST']).read_text())
    arm = os.environ['ISSUE308_ARM']
    variant = build['variants'][arm]
    root = Path(variant['overlay']).resolve()
    assert Path(kvikio.__file__).resolve().is_relative_to(root)
    for relative, expected in variant['files'].items():
        assert hashlib.sha256((root/relative).read_bytes()).hexdigest() == expected, relative
    mappings = []
    for line in Path('/proc/self/maps').read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6 or not fields[5].startswith('/'):
            continue
        path = Path(fields[5]).resolve()
        if '/kvikio/_lib/' in str(path) and path.suffix == '.so':
            relative = str(path.relative_to(root))
            assert hashlib.sha256(path.read_bytes()).hexdigest() == variant['files'][relative]
            mappings.append(str(path))
    assert str(Path(native.__file__).resolve()) in mappings
    return dict(arm=arm, version=kvikio.__version__, path=kvikio.__file__,
                native=str(Path(native.__file__).resolve()),
                native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
                mappings=sorted(set(mappings)), source_commit=build['source_commit'])
