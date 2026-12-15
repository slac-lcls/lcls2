"""Extract all steady submissions and slot overlap from an exported Nsight SQLite."""
import argparse
import json
from pathlib import Path
import re
import sqlite3


def budget_windows(plans):
    """Fail closed on the measured ten-event admission interval."""
    windows = []
    for plan in plans:
        costs = [event['read'] + event['prepared'] + event['parser'] for event in plan['costs']]
        target = plan['per_slot_target']
        assert plan['events'] == 20 and plan['sizes'] == [10, 10] and len(costs) == 20
        lower, upper = sum(costs[:10]), sum(costs[:11])
        assert lower <= target < upper and sum(costs[10:]) <= target
        windows.append(dict(batch=plan['batch'], lower_inclusive=lower,
                            allowance=target, upper_exclusive=upper))
    return windows


def analyze(path):
    db = sqlite3.connect(f'file:{path.resolve()}?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    ranges = list(db.execute('SELECT * FROM NVTX_EVENTS WHERE end IS NOT NULL ORDER BY start'))
    result = []
    for row in ranges:
        match = re.fullmatch(r'measure/submit(\d+)/batch(\d+)/slot(\d+)/n(\d+)', row['text'] or '')
        if not match:
            continue
        seq, batch, slot, size = map(int, match.groups())
        pool, = [r for r in ranges if r['text']=='pool/submit' and
                 row['start']<=r['start'] and r['end']<=row['end'] and r['globalTid']==row['globalTid']]
        apis = [dict(r) for r in db.execute('''SELECT a.start/1e6 start_ms,a.end/1e6 end_ms,
            (a.end-a.start)/1e6 duration_ms,s.value name,a.correlationId
            FROM CUPTI_ACTIVITY_KIND_RUNTIME a JOIN StringIds s ON s.id=a.nameId
            WHERE a.start>=? AND a.start<? AND a.globalTid=? ORDER BY a.start''',
            (pool['start'],pool['end'],pool['globalTid']))]
        kernels = [dict(r) for r in db.execute('''SELECT k.start/1e6 start_ms,k.end/1e6 end_ms,
            k.streamId,k.correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON s.id=k.shortName
            JOIN CUPTI_ACTIVITY_KIND_RUNTIME a ON a.correlationId=k.correlationId
            WHERE s.value='hold_sum' AND a.start>=? AND a.start<? AND a.globalTid=?''',
            (pool['start'],pool['end'],pool['globalTid']))]
        if len(kernels)!=1:
            raise ValueError(f'submit{seq}: expected one correlated hold_sum kernel, got {len(kernels)}')
        result.append(dict(seq=seq,batch=batch,slot=slot,events=size,
            submit_ms=[row['start']/1e6,row['end']/1e6],
            pool_ms=[pool['start']/1e6,pool['end']/1e6], kernel=kernels[0],
            synchronizations=[a for a in apis if 'Synchronize' in a['name']],
            allocation_calls=[a for a in apis if any(n in a['name'] for n in ('Alloc','Malloc','Free'))],
            long_pool_calls=[a for a in apis if a['duration_ms']>=1]))
    expected = list(range(4,12))
    if [r['seq'] for r in result] != expected:
        raise ValueError('analysis requires the complete120-event profile, steady seq4..11')
    pairs=[]
    for left,right in zip(result[::2],result[1::2]):
        assert left['slot']==0 and right['slot']==1 and left['batch']==right['batch']
        a,b=left['kernel'],right['kernel']
        start,end=max(a['start_ms'],b['start_ms']),min(a['end_ms'],b['end_ms'])
        pairs.append(dict(submissions=[left['seq'],right['seq']],overlap_ms=max(0,end-start),
                          overlap_interval_ms=[start,end] if start<end else None))
    long_calls=[]
    for api in db.execute('''SELECT a.start,a.end,s.value name,a.correlationId,a.globalTid
        FROM CUPTI_ACTIVITY_KIND_RUNTIME a JOIN StringIds s ON s.id=a.nameId
        WHERE a.end-a.start>=1000000 ORDER BY a.start'''):
        enclosing=[r for r in ranges if r['globalTid']==api['globalTid'] and
                   r['start']<=api['start'] and api['end']<=r['end']]
        enclosing.sort(key=lambda r:r['end']-r['start'])
        long_calls.append(dict(name=api['name'],start_ms=api['start']/1e6,end_ms=api['end']/1e6,
            duration_ms=(api['end']-api['start'])/1e6,correlationId=api['correlationId'],
            nvtx=[r['text'] for r in enclosing]))
    # GPU copy intervals identify actual streams, not the Python pointer values.
    copies=[dict(r) for r in db.execute('''SELECT streamId,copyKind,srcKind,dstKind,
        count(*) calls,sum(bytes) bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
        GROUP BY streamId,copyKind,srcKind,dstKind''')]
    streams=[dict(r) for r in db.execute('SELECT * FROM TARGET_INFO_CUDA_STREAM')]
    return dict(source=str(path.resolve()),time_units='report milliseconds; no timestamp shift',
        steady_submissions=result,pairs=pairs,overlapping_pairs=sum(p['overlap_ms']>0 for p in pairs),
        expected_pairs=4,host_sync_calls_in_steady_pool_submit=sum(len(s['synchronizations']) for s in result),
        long_cuda_calls=long_calls,copy_streams=copies,stream_metadata=streams,
        limitation='Overlap and submit joins only; classify all read/retirement/allocation waits separately. No whole-pipeline wait-free claim.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('sqlite',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    result=analyze(a.sqlite)
    with a.output.open('x') as out:
        json.dump(result,out,indent=2);out.write('\n')
    print(json.dumps({k:result[k] for k in ('overlapping_pairs','expected_pairs','host_sync_calls_in_steady_pool_submit')}))


if __name__=='__main__':
    main()
