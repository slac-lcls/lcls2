"""Run one CPU reference and the identical real-DataSource probe in two builds."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from support import load_builds, verify_cases, REVISIONS
from probe import DIRECTORY
from analyze import budget_windows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--builds', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--directory', default=DIRECTORY)
    p.add_argument('--events', type=int, default=120)
    p.add_argument('--budget-gib', type=float, default=1.46)
    p.add_argument('--pinned-mib', type=int, default=64)
    p.add_argument('--slot-ms', type=float, default=250)
    p.add_argument('--background-ms', type=float, default=500)
    p.add_argument('--order', choices=('AB','BA'), default='AB')
    p.add_argument('--no-profile', action='store_true', help='GPU budget/correctness preflight; no Nsight')
    a = p.parse_args()
    manifests = load_builds(a.builds.resolve())
    output = a.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    version = None if a.no_profile else subprocess.check_output(['nsys','--version'],text=True).strip()
    probe = Path(__file__).with_name('probe.py').resolve()
    common = ['--directory',a.directory,'--events',str(a.events),'--budget-gib',str(a.budget_gib),
              '--pinned-mib',str(a.pinned_mib),'--slot-ms',str(a.slot_ms),
              '--background-ms',str(a.background_ms)]
    commands, cases = {}, {}
    (output/'config.json').write_bytes(Path(__file__).with_name('config.json').read_bytes())
    for arm in 'AB':
        (output/f'{arm}-build-manifest.json').write_text(json.dumps(manifests[arm],indent=2)+'\n')
    def run(arm, label, arguments, profile):
        manifest = manifests[arm]
        env = dict(os.environ, PS_PARALLEL='none',MPICH_GPU_SUPPORT_ENABLED='0',
                   PYTHONPATH='',PYTHONNOUSERSITE='1',CUPY_CUDA_PER_THREAD_DEFAULT_STREAM='0',CUDA_LAUNCH_BLOCKING='0')
        env['PATH'] = str(Path(manifest['python']).parent)+os.pathsep+os.pathsep.join(
            x for x in os.environ.get('PATH','').split(os.pathsep)
            if x and not x.rstrip('/').endswith('/install_psana/bin'))
        libs=[str(Path(manifest['conda_prefix'])/'lib')]
        cuda=os.environ.get('CUDA_HOME')
        if cuda:
            libs += [str(Path(cuda)/s) for s in ('lib64','targets/x86_64-linux/lib') if (Path(cuda)/s).is_dir()]
        env['LD_LIBRARY_PATH']=os.pathsep.join(libs)
        command=[manifest['python'],str(probe),'--manifest',str(output/f'{arm}-build-manifest.json')]+common+arguments
        if profile:
            command=['nsys','profile','--trace=cuda,nvtx,osrt','--sample=none','--cpuctxsw=none',
                '--capture-range=cudaProfilerApi','--capture-range-end=stop','-o',str(output/arm)]+command
        command=['bash','--noprofile','--norc','-c','set -e; source "$1"; shift; exec "$@"',
                 'issue308',manifest['activation']]+command
        commands[label]=command
        (output/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
        print('SOURCE',label,manifest['activation'],flush=True)
        with (output/f'{label}.log').open('w') as log:
            subprocess.run(command,env=env,cwd=output,stdout=log,stderr=subprocess.STDOUT,check=True)
    reference=output/'cpu-reference.json'
    run('B','cpu-reference',['--reference-only','--output',str(reference)],False)
    for arm in a.order:
        run(arm,arm,['--reference',str(reference),'--output',str(output/f'{arm}.json')],not a.no_profile)
        case=cases[arm]=json.loads((output/f'{arm}.json').read_text())
        assert case['revision']==REVISIONS[arm] and case['correctness_passed']
        if not a.no_profile:
            assert (output/f'{arm}.nsys-rep').stat().st_size>0
    verify_cases(cases)
    for key in ('settings','values','io_paths','setup','kvikio'):
        assert cases['A'][key]==cases['B'][key], key
    assert [p['sizes'] for p in cases['A']['plans']] == [p['sizes'] for p in cases['B']['plans']]
    for arm,case in cases.items():
        assert all(p['sizes']==[10,10] for p in case['plans']), arm
        assert case['blocking_publication_fallbacks']==case['pressure_trims']==0
        budget_windows(case['plans'])
    summary=dict(profiled=not a.no_profile,order=a.order,nsys_version=version,revisions=REVISIONS,
        settings=cases['B']['settings'],reference=str(reference),correctness_passed=True,
        split_sizes={arm:[p['sizes'] for p in case['plans']] for arm,case in cases.items()},
        io_paths=cases['B']['io_paths'],background_ms=a.background_ms,slot_ms=a.slot_ms,
        peak_publication_pinned_bytes={arm:c['peak_publication_pinned_bytes'] for arm,c in cases.items()},
        budget_windows={arm:budget_windows(c['plans']) for arm,c in cases.items()},
        timeline_verdict='uninspected; full DataSource trace with first40 events marked warmup')
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
