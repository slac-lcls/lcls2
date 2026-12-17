"""Read recovered Nsight exports; separate caller waits from worker-copy waits.

Usage: python3 inspect_refill_waits.py /absolute/path/nsight-datasource
Output is JSON. Databases are opened read-only; no CUDA environment is needed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sqlite3


def interval(row):
    return dict(start_ms=row['start'] / 1e6, end_ms=row['end'] / 1e6,
                duration_ms=(row['end'] - row['start']) / 1e6)


def inspect(path):
    with sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        ranges = list(db.execute('SELECT * FROM NVTX_EVENTS WHERE end IS NOT NULL ORDER BY start'))
        submissions = {}
        for row in ranges:
            match = re.fullmatch(r'(warmup|measure)/submit(\d+)/batch(\d+)/slot(\d+)/n10', row['text'] or '')
            if match:
                submissions[int(match[2])] = row
        if sorted(submissions) != list(range(12)):
            raise ValueError('Expected the complete original 12-submission DataSource capture')
        apis = list(db.execute('''SELECT a.*, s.value name FROM CUPTI_ACTIVITY_KIND_RUNTIME a
                                 JOIN StringIds s ON s.id=a.nameId ORDER BY a.start'''))
        copies = list(db.execute('''SELECT m.*, a.start api_start, a.end api_end,
                                          a.globalTid worker_tid, s.value api_name
                                   FROM CUPTI_ACTIVITY_KIND_MEMCPY m
                                   JOIN CUPTI_ACTIVITY_KIND_RUNTIME a
                                     ON a.correlationId=m.correlationId
                                   JOIN StringIds s ON s.id=a.nameId
                                   WHERE m.copyKind=1 ORDER BY a.start'''))
        kernels = list(db.execute('''SELECT k.*,s.value name FROM CUPTI_ACTIVITY_KIND_KERNEL k
                                    JOIN StringIds s ON s.id=k.shortName ORDER BY k.start'''))
        refills = []
        for seq in range(2, 12, 2):
            previous, current = submissions[seq - 1], submissions[seq]
            start, end, tid = previous['end'], current['start'], current['globalTid']
            main_ranges = [r for r in ranges if r['globalTid'] == tid
                           and start <= r['start'] and r['end'] <= end]
            retire, = [r for r in main_ranges if r['text'] == 'pool/retire_begin']
            issue, = [r for r in main_ranges if (r['text'] or '').startswith('ds/issue/')]
            wait, = [r for r in main_ranges if (r['text'] or '').startswith('ds/wait/')]
            candidates = [c for c in copies if issue['start'] <= c['api_start'] < wait['end']]
            first = candidates[0]
            worker_ranges = [r for r in ranges if r['text'] == 'posix_device_read()'
                             and r['globalTid'] == first['worker_tid']
                             and r['start'] <= first['api_start'] < r['end']]
            worker_range, = worker_ranges
            syncs = [a for a in apis if a['name'] == 'cuStreamSynchronize'
                     and a['globalTid'] == first['worker_tid']
                     and first['api_end'] <= a['start'] < worker_range['end']]
            if not syncs:
                raise ValueError('First fallback copy lacks its worker synchronization')
            sync = syncs[0]
            background = [k for k in kernels if k['name'] == 'default_background'
                          and k['start'] < first['api_start'] < k['end']]
            refills.append(dict(
                previous_submission=seq - 1, next_submission=seq,
                gap_ms=(end - start) / 1e6,
                caller_retire=interval(retire), caller_issue=interval(issue),
                caller_read_wait=interval(wait),
                other_caller_ms=((end - start) - sum(r['end'] - r['start']
                                  for r in (retire, issue, wait))) / 1e6,
                first_h2d=dict(**interval(first), stream_id=first['streamId'],
                               bytes=first['bytes'], correlation_id=first['correlationId'],
                               api_start_ms=first['api_start'] / 1e6,
                               api_end_ms=first['api_end'] / 1e6,
                               api_name=first['api_name'],
                               enqueue_to_gpu_start_ms=(first['start'] - first['api_end']) / 1e6),
                worker_sync=dict(**interval(sync), global_tid=sync['globalTid'],
                                 correlation_id=sync['correlationId']),
                worker_read=dict(**interval(worker_range), global_tid=worker_range['globalTid']),
                pending_background=[dict(**interval(k), stream_id=k['streamId']) for k in background],
                slot0_hold=[dict(**interval(k), stream_id=k['streamId']) for k in kernels
                            if k['name'] == 'hold_sum' and k['streamId'] == 13
                            and submissions[seq - 2]['start'] <= k['start'] < current['start']],
            ))
        return dict(sqlite=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    time_units='original report milliseconds; no shift',
                    stream_metadata=[dict(r) for r in db.execute('SELECT * FROM TARGET_INFO_CUDA_STREAM')],
                    refills=refills,
                    accounting='Caller retirement, issue, read wait and other partition the gap. '
                               'Worker sync/copy intervals overlap caller intervals; never add them again.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('artifacts', type=Path)
    args = parser.parse_args()
    results = {f'{mode}-{arm}': inspect(args.artifacts / f'profile-{mode}-01' / f'{arm}.sqlite')
               for mode in ('stress', 'natural') for arm in ('A', 'B')}
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
