"""Check matched B/C correctness and correlate refill copies with background kernels."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3

BASE = Path(__file__).resolve().parent.with_name('issue308_datasource')
spec = importlib.util.spec_from_file_location('datasource_analysis', BASE/'analyze.py')
shared = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)


def read_copies(path):
    with sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        ranges = list(db.execute('SELECT * FROM NVTX_EVENTS WHERE end IS NOT NULL ORDER BY start'))
        copies = list(db.execute('''SELECT m.*,a.start api_start,a.end api_end,a.globalTid worker
            FROM CUPTI_ACTIVITY_KIND_MEMCPY m JOIN CUPTI_ACTIVITY_KIND_RUNTIME a
            ON a.correlationId=m.correlationId JOIN StringIds s ON s.id=a.nameId
            WHERE m.copyKind=1 AND s.value LIKE 'cuMemcpyHtoDAsync%' ORDER BY a.start'''))
        backgrounds = list(db.execute('''SELECT k.*,a.start api_start FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON s.id=k.shortName JOIN CUPTI_ACTIVITY_KIND_RUNTIME a
            ON a.correlationId=k.correlationId WHERE s.value='default_background' ORDER BY a.start'''))
        flags = {r['streamId']:r['flag'] for r in db.execute('SELECT * FROM TARGET_INFO_CUDA_STREAM')}
        refills=[]
        for batch in range(4,8):
            issue, = [r for r in ranges if r['text']==f'ds/issue/batch{batch}/slot0/n10']
            wait, = [r for r in ranges if r['text']==f'ds/wait/batch{batch}/slot0/n10']
            reads = [r for r in copies if issue['start']<=r['api_start']<wait['end']]
            assert sum(r['bytes'] for r in reads) == 335571760
            first=reads[0]
            prior=[r for r in backgrounds if r['api_start']<issue['start']]
            pending=[r for r in prior if r['end']>first['api_start']]
            overlapped=[r for r in pending if r['start']<=first['start'] and first['end']<r['end']]
            refills.append(dict(batch=batch, stream=first['streamId'], stream_flag=flags[first['streamId']],
                issue_ms=[issue['start']/1e6,issue['end']/1e6], wait_ms=[wait['start']/1e6,wait['end']/1e6],
                first_copy_api_ms=[first['api_start']/1e6,first['api_end']/1e6],
                first_copy_gpu_ms=[first['start']/1e6,first['end']/1e6],
                gpu_start_minus_api_return_ms=(first['start']-first['api_end'])/1e6,
                correlation_id=first['correlationId'],
                pending_backgrounds=[[r['start']/1e6,r['end']/1e6] for r in pending],
                copy_overlaps_background=bool(overlapped), bytes=sum(r['bytes'] for r in reads)))
        return refills


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('profiles',type=Path)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    result={}
    for mode in ('stress','natural'):
        cases={arm:json.loads((args.profiles/mode/f'{arm}.json').read_text()) for arm in ('B','C')}
        for key in ('settings','values','setup','imports','native_imports','harness_sha256',
                    'support_sha256','config_sha256','reference_sha256','extension_probe_sha256'):
            assert cases['B'][key]==cases['C'][key], key
        assert cases['B']['dependency']['native_sha256']!=cases['C']['dependency']['native_sha256']
        for arm,case in cases.items():
            assert case['correctness_passed'] and len(case['values'])==120
            assert case['dependency']['arm']==arm and not case['null_barrier']
            assert case['io_paths']==['CPU-fallback']
            assert case['blocking_publication_fallbacks']==case['pressure_breaks']==case['pressure_trims']==0
            shared.budget_windows(case['plans'])
            sqlite=args.profiles/mode/f'{arm}.sqlite'
            timeline=shared.analyze(sqlite)
            assert timeline['overlapping_pairs']==4 and timeline['host_sync_calls_in_steady_pool_submit']==0
            refills=read_copies(sqlite)
            for r in refills:
                assert r['stream_flag']==(2 if arm=='C' else 1)
                obs,=[o for o in case['read_background'] if o['batch']==r['batch'] and o['slot']==0 and o['operation']=='issue']
                r['background_pending_at_issue']=obs['pending_before']
                if mode=='stress':
                    assert obs['pending_before'] and r['pending_backgrounds'], (arm,r)
                    assert r['copy_overlaps_background']==(arm=='C'), (arm,r)
                else:
                    assert not obs['pending_before'] and not r['pending_backgrounds']
            result[f'{mode}-{arm}']=dict(refills=refills,overlapping_pairs=timeline['overlapping_pairs'],
                submit_syncs=timeline['host_sync_calls_in_steady_pool_submit'],
                report_sha256=hashlib.sha256((args.profiles/mode/f'{arm}.nsys-rep').read_bytes()).hexdigest(),
                dependency=case['dependency'],peak_pinned=case['peak_publication_pinned_bytes'],
                split_sizes=[p['sizes'] for p in case['plans']])
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print('All B/C correctness, stream flags, actual refill-copy overlap and steady slot overlap checks passed')


if __name__=='__main__':
    main()
