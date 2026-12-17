"""Same real-data probe with read/background observations and dependency provenance."""
import functools
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

from provenance import dependency

BASE = Path(__file__).resolve().parent.with_name('issue308_datasource')
sys.path.insert(0, str(BASE))  # Harness helpers only; psana uses its normal install.
spec = importlib.util.spec_from_file_location('issue308_datasource_probe', BASE/'probe.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
observations = []
original_install = base.Trace.install


def install(trace):
    original_install(trace)
    from psana.gpu.gpu_events import GpuEventManager
    for method, label in (('_issue_gpu_read', 'issue'), ('_wait_gpu_read', 'wait')):
        def factory(original, label=label):
            @functools.wraps(original)
            def call(manager, owner, *args, **kwargs):
                slot = args[0] if label == 'issue' else owner.slot.slot_id
                row = dict(operation=label, batch=manager._input_batch_id,
                           slot=slot, submissions_so_far=trace.sequence,
                           background_generation=trace.sequence//2,
                           pending_before=not trace.cp.cuda.Stream.null.done)
                result = original(manager, owner, *args, **kwargs)
                row['pending_after'] = not trace.cp.cuda.Stream.null.done
                observations.append(row)
                return result
            return call
        trace.patch(GpuEventManager, method, factory)


def main():
    before = dependency()
    base.Trace.install = install
    try:
        base.main()
    finally:
        base.Trace.install = original_install
    assert dependency() == before
    output = Path(sys.argv[sys.argv.index('--output') + 1])
    value = json.loads(output.read_text())
    value['dependency'] = before
    value['read_background'] = observations
    value['extension_probe_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    output.write_text(json.dumps(value, indent=2)+'\n')


if __name__ == '__main__':
    main()
