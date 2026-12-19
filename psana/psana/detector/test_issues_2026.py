#!/usr/bin/env python
"""./lcls2/psana/psana/detector/test_issues_2026.py <TNAME> [-h]"""

import sys
import logging

SCRNAME = sys.argv[0].rsplit('/')[-1]
global STRLOGLEV # sys.argv[2] if len(sys.argv)>2 else 'INFO'
global INTLOGLEV # logging._nameToLevel[STRLOGLEV]
logger = logging.getLogger(__name__)


def ds_run_det(exp='ascdaq18', run=171, detname='epixhr', **kwa):
    from psana import DataSource
    ds = DataSource(exp=exp, run=run, **kwa)
    orun = next(ds.runs())
    det = orun.Detector(detname)
    return ds, orun, det


def issue_2026_02_04():
    """jungfrau_dark_proc -k exp=mfx100848724,run=49 -d jungfrau -o ./work1 --nrecs 50 --nrecs1 50 --stepnum 1
       ISSUE: continue seems does not work in the step loop
       PROBLEM: loop is terminated earlier due to max_events=100
       FIX: increase 'max_events':100000
    """
    from psana import DataSource
    #ds = DataSource(exp='mfx100848724', run=49)
    ds = DataSource(exp='mfx100848724', run=49, **{'max_events':100000})
    orun = next(ds.runs())
    det = orun.Detector('jungfrau')
    for istep, step in enumerate(orun.steps()):
        print('begin step: %d' % istep)
        if istep == 0:
            continue
        print('end of step: %d' % istep)
    print('end of step loop')


def issue_2026_02_26():
    """ISSUE: command
              jungfrau_dark_proc -k exp=xppc00125,run=6 -d jungfrau1M -o work1 --stepnum 0
              does not work (work in old release) because of mpi features
       PROBLEM: dskwargs={...,'smd_callback': None}
       FIX: remove 'smd_callback': None from dskwargs
    """
    if False:
        import os
        os.environ['PS_EB_NODES']='1'
        os.environ['PS_SRV_NODES']='1'

        import psutil
        cpu_num = psutil.Process().cpu_num()

        from psana.detector.Utils import get_hostname
        hostname = get_hostname()

        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        size = comm.Get_size()

        s_rsch = 'rank:%03d/%03d-cpu:%03d-%s' % (rank, size, cpu_num, hostname)
        print('>>>> %s sys.argv: %s' % (s_rsch, sys.argv))

    from psana.detector.NDArrUtils import info_ndarr
    from psana import DataSource
    #[I] UtilsJungfrauCalib.py L0163 DataSource dskwargs: {'exp': 'xppc00125', 'run': 6, 'max_events': 10000, 'batch_size': 2, 'smd_callback': None}
    #dskwargs={'exp': 'xppc00125', 'run': 6, 'max_events': 10000, 'batch_size': 2, 'smd_callback': None}
    dskwargs={'exp': 'xppc00125', 'run': 6, 'max_events': 10000, 'batch_size': 2}
    ds = DataSource(**dskwargs)
    #run = next(ds.runs())
    for irun, run in enumerate(ds.runs()):
      logger.info('\n%s runnum %d %s' % (20*'=', run.runnum, 20*'='))
      det = run.Detector('jungfrau1M')
      for istep, step in enumerate(run.steps()):
        print('begin step: %d' % istep)
        for ievt, evt in enumerate(step.events()):
            if ievt<10:
                raw = det.raw.raw(evt)
                print(info_ndarr(raw, 'ev: %03d raw' % ievt))
        print('end of step: %d' % istep)
    print('end of step loop')


def issue_2026_03_16():
    """ISSUE: Hi Mikhail, I looked into the problem Valerio/Chris reported and traced it to the Jungfrau pedestals
         deployed for mfx100848724, starting from run 49. It looks like the deployed pedestal constants have
         the wrong dtype: float64 instead of the expected float32. Because of that, det.raw.calib(evt) fails
         for runs that resolve to this pedestal. I reproduced the failure for mfx100848724, run 51.
       PROBLEM:
       FIX:
    """
    import psana
    ds = psana.DataSource(exp="mfx100848724", run=51, dir="/sdf/data/lcls/ds/prj/public01/xtc", max_events=10)
    run = next(ds.runs())
    det = run.Detector("jungfrau")

    for evt in run.events():
        data = det.raw.raw(evt)  # raw data
        print(f"Extracted raw for {evt}")
        data = det.raw.calib(evt)  # calibrated data
        print(f"Extracted calib for {evt}")



def issue_2026_03_27(args):
    """ISSUE: 2026-03-26 3:20PM O'Grady, Paul Christopher
              Dubrovin, Mikhail?; Vincent Esposito <vincent.esposito@stanford.edu>?
              Hi Mikhail, Vincent sees unusual looking images for the jungfrau 1M in xppc00125 run 77 (see attached).
              I think Vincent deployed a dark using run 76.  Can you have a look to see if you see anything wrong?
       REASON: detector does not work. Dark raw intensity jumps between 3k and 50k
       FIX: Vincent will meet with detector grp

       datinfo -k exp=xppc00125,run=77 -d jungfrau1M
    """
    import os
    import numpy as np
    from psana import DataSource
    from psana.detector.UtilsGraphics import gr, fleximage, fleximagespec
    import psana.detector.NDArrUtils as ndu # info_ndarr, shape_nda_as_3d, reshape_to_3d # shape_as_3d, shape_as_3d
    #from time import sleep

    events = 20

    ds = DataSource(exp='xppc00125', run=77, **{'max_events':events})
    run = next(ds.runs())
    det = run.Detector('jungfrau1M')

    peds = det.raw._pedestals()
    mask = det.raw._mask();
    mask_default = det.raw._mask_default()
    mask_calib_or_default = det.raw._mask_calib_or_default()
    mask_edges = det.raw._mask_edges(edge_rows=0, edge_cols=0)
    mask_center = det.raw._mask_center()
    mask_neighbors = det.raw._mask_neighbors(mask_default)
    stat = det.raw._status() #; stat.shape = (3*512, 1024)
    mask_stat = det.raw._mask_from_status(gain_range_inds=(0,)) #; mask_stat.shape = (512, 1024)
    print(ndu.info_ndarr(peds,                  'XXX peds', last=10))
    print(ndu.info_ndarr(stat,                  'XXX stat', last=10))
    print(ndu.info_ndarr(mask_stat,             'XXX _mask_stat', last=10))
    print(ndu.info_ndarr(mask_default,          'XXX _mask_default', last=10))
    print(ndu.info_ndarr(mask_calib_or_default, 'XXX _mask_calib_or_default', last=10))
    print(ndu.info_ndarr(mask_edges,            'XXX _mask_edges', last=10))
    print(ndu.info_ndarr(mask_center,           'XXX _mask_center', last=10))
    print(ndu.info_ndarr(mask_neighbors,        'XXX _mask_neighbors', last=10))
    print(ndu.info_ndarr(mask,                  'XXX _mask', last=10))

    plot_image = True # False

    if True:
        flimg = None
        for nevt,evt in enumerate(run.events()):
            #if nevt>events-1: break
            raw   = det.raw.raw(evt)
            if raw is None: continue

            print('=== evt:%03d'%nevt)
            print(ndu.info_ndarr(raw, '=== evt:%03d raw' % nevt, last=10))
            img = raw[0,:]
            #img = raw[1,:]
            #img.shape = (2*512, 1024)
            #calib = det.raw.calib(evt)
            #print(ndu.info_ndarr(calib, '    calib', last=10))
            #print('>> end calib')
            #img = det.raw.image(evt)
            #img = calib
            #img = mask
            #img = mask_edges
            #img = stat
            #img = det.raw.image(evt, nda=calib)
            #img = calib; img.shape = (512, 1024)
            #img = raw; img.shape = (512, 1024)
            #img = ndu.reshape_to_3d(peds)
            #img.shape = (512, 1024)
            #img = peds[0,0,:]
            #img = peds; img.shape = (3*512, 1024)
            #print('evt:', nevt)
            #print('    raw  :', raw.shape)
            #print('    calib:', calib.shape)

            print(ndu.info_ndarr(img, '            img', last=10))

            if plot_image:
                if flimg is None:
                    #flimg = fleximage(img, h_in=10, w_in=12)
                    flimg = fleximagespec(img, h_in=7, w_in=20)
                    gr.plt.ion()
                #print('    image:', img.shape)
                title = 'evt %02d test image'%nevt
                #flimg.fig.suptitle(title, fontsize=16)
                gr.set_win_title(flimg.fig, titwin=title)
                flimg.update(img)
                #gr.draw_fig(flimg.fig)
                #gr.save_fig(flimg.fig, fname='img_det_raw_raw.png', verb=True)
                #gr.draw_fig(flimg.fig)
                #flimg.fig.canvas.draw_idle()
                gr.show(mode='DO NOT HOLD', pause_sec=1)
                #gr.plt.show(block=False)
                #gr.plt.pause(0.01)
        if plot_image: gr.show()


def issue_2026_04_01(args):
    """ISSUE:
       PROBLEM:
       FIX:

    datinfo -k exp=tstx00117,run=330,dir=/sdf/data/lcls/drpsrcf/ffb/users/tst_data/tst/tstx00117/xtc/ -d epixuhr3x2

    """
    print('test of emulated data for epixuhr3x2')

    import os
    import numpy as np
    from psana import DataSource
    from psana.detector.UtilsGraphics import gr, fleximage, fleximagespec
    import psana.detector.NDArrUtils as ndu
    import psana.detector.UtilsEpixUHR as ueu
    #from time import sleep

    events = 20

    ds = DataSource(exp='tstx00117', run=330, dir='/sdf/data/lcls/drpsrcf/ffb/users/tst_data/tst/tstx00117/xtc/', **{'max_events':events})
    run = next(ds.runs())
    det = run.Detector('epixuhr3x2')

    #peds = det.raw._pedestals()
    #mask = det.raw._mask();
    #print('type(det)', type(det))
    print('det.raw._segment_numbers', det.raw._segment_numbers)

    #cfgs = getattr(det, 'config')._seg_configs() # dict for {<segnum>: <psana.container.Container object>}
    cfgs = det.config._seg_configs()

    isubtest = 0o7777 if args.subtest is None else int(args.subtest)
    if isubtest & 1:
        print('cfgs:', cfgs)
        print('type(cfgs):', type(cfgs))
        print('cfgs[0]:', cfgs[0])
        print('dir(cfgs[0]):', dir(cfgs[0]))
        print('cfgs[0].config:', cfgs[0].config)

    if isubtest & 2:
        from psana.app.config_dump import dump
        attrlist=[]
        for myobj in cfgs.values():
            dump(myobj, attrlist)

    if isubtest & 4:
      for segnum in det.raw._segment_numbers:
        cfg = cfgs.get(segnum, None)
        if cfg is None:
            print('segment %d configuration is None' % segnum)
            continue
        segcfg = cfg.config
        #print('segment %d configuration: %s' % (segnum, str(dir(cfg.config))))
        print('gainAsic:', segcfg.gainAsic)
        print(ndu.info_ndarr(segcfg.gainCSVAsic, 'gainCSVAsic:'))
      print(ndu.info_ndarr(ueu.cbits_epixuhr(det), '== cbits_epixuhr(det):'))
      print(ndu.info_ndarr(ueu.gains_epixuhr(det), '== gains_epixuhr(det):'))

    if isubtest & 8:
        cbits = ueu.cbits_epixuhr(det)
        print(ndu.info_ndarr(ueu.cbits_epixuhr(det), 'cbits_epixuhr(det):'))
        print(ndu.info_ndarr(ueu.gains_epixuhr(det), 'gains_epixuhr(det):'))
        gmaps = ueu.gain_maps_epixuhr(cbits)
        print(ueu.info_gain_mode_arrays(gmaps, first=0, last=5, spacer='\n    ', cmt='gain mode arrays:'))


def issue_2026_04_10(args):
    """ISSUE: Hart, Philip Adam, Apr 10, 2026, at 10:50AM
              O'Grady, Paul Christopher; Dubrovin, Mikhail; Uervirojnangkoorn, Monarin; Siddiqui, Khalid
              Hi, it's a bit hard to demonstrate the pedestal claim clearly since the raw data doesn't match the calib ordering (so I claim) but
              python -i /sdf/home/p/philiph/repos/beamtime-calibration-suite/standalone_scripts/uedPedCheck.py
              plots a dark frame image and the pixels that Mona has set low don't get pedestal subtracted.
              Thanks,Philip

              datinfo -k exp=ued1016014,run=51 -d epixquad1kfps
              datinfo -k exp=ued1015999,run=185 -d epixquad1kfps
              datinfo -k exp=ued1011136,run=206 -d epixquad1kfps
              ('epixquad1kfps', 'raw') : <class 'psana.detector.epix10ka.epix10ka_raw_2_0_1'>
       PROBLEM:
       FIX:
    """
    from psana import DataSource
    from time import time
    import sys
    import numpy as np
    import matplotlib.pyplot as plt
    import psana.detector.NDArrUtils as ndu

    def plot_image(image, title='image', call_clf=True, figsize=None, block_show=True,\
                   pos=(10,10), vmin=None, vmax=None, fname=None):
        #if call_clf: plt.clf()
        fig = plt.figure(figsize=figsize)
        axim = fig.add_axes((0.08, 0.05, 0.89, 0.93)) #, **kwa)
        imsh = axim.imshow(image, vmin=vmin, vmax=vmax)
        fig.canvas.manager.set_window_title(title)
        #plt.title(title)
        fig.canvas.manager.window.move(pos[0], pos[1])
        plt.show(block=block_show)
        if fname is not None:
            print(f'save plot in file: {fname}')
            fig.savefig(fname) #, **kwa)

    isubtest = 0o7777 if args.subtest is None else int(args.subtest)

    exp, run, detname = ('ued1015999', 185, 'epixquad1kfps') if isubtest & 16 else\
                        ('ued1011136', 206, 'epixquad1kfps') if isubtest & 32+64 else\
                        ('ued1016014',  50, 'epixquad1kfps')

    ds = DataSource(exp=exp, run=run, detectors=[detname])
    myrun = next(ds.runs())
    det = myrun.Detector(detname)

    if isubtest & 1:
        while True:
            evt = next(myrun.events())
            #det.raw._raw_buf = None
            t0_sec = time()
            raw = det.raw.raw(evt) #, copy=False)
            print('XXX det.raw.raw(evt) time: %.6f sec' % (time() - t0_sec))

            cal = det.raw.calib(evt)
            print('XXX AreaDetectorRaw.raw IS CALLED TWISE')

            rimg = det.raw.image(evt, raw)
            dimg = det.raw.image(evt)
            #peds = det.calibconst["pedestals"][0] # shape (7, 4, 352, 384)
            #pimg = det.raw.image(evt, peds[0])
            cimg = det.raw.image(evt, cal)
            break

        print(ndu.info_ndarr(raw, 'raw:'))
        print(ndu.info_ndarr(cal, 'cal:'))
        #print(ndu.info_ndarr(pimg, 'pimg:'))
        print(ndu.info_ndarr(dimg, 'dimg:'))
        print(ndu.info_ndarr(rimg, 'rimg:'))
        print(ndu.info_ndarr(cimg, 'cimg:'))

        #plot_image(pimg, title='peds', call_clf=False)
        #plot_image(dimg.clip(-50, 500), title='default image, clipped', call_clf=True)
        plot_image(rimg, title='raw, image', block_show=False, pos=(10,0), fname='img-phil-raw.png')
        plot_image(cimg.clip(-50, 500), title='calib, clipped', block_show=True, pos=(400,0), fname='img-phil-calib.png')

    if isubtest & 2:
        #while True:
            #evt = next(myrun.events())
        for nevt,evt in enumerate(myrun.events()):
            #det.raw._raw_buf = None
            arr = det.raw._array(evt)
            raw = det.raw.raw(evt) #, copy=False)
            cal = det.raw.calib(evt)
            print('XXX === evt: %03d' % nevt)
            print(ndu.info_ndarr(raw, 'raw'))
            print(ndu.info_ndarr(cal, 'cal'))
            #print(ndu.info_ndarr(arr, 'arr'))
            if nevt>1: break
        #import matplotlib
        #print(matplotlib.get_backend())
        #plot_image(arr, title='det.raw._array', figsize=(8,8), block_show=False, pos=(500,0))
        if isubtest & 4:
          plot_image(ndu.reshape_to_2d(raw), title='raw as 2d', figsize=(4,8), block_show=False, pos=(10,0))
          plot_image(ndu.reshape_to_2d(cal), title='cal as 2d', figsize=(4,8), block_show=False, pos=(350,0), vmin=0, vmax=5)
          plot_image(ndu.reshape_to_2d(cal), title='cal as 2d re-scailed', figsize=(4,8), block_show=True,  pos=(700,0), vmin=-5, vmax=5)
        if isubtest & 8:
          plot_image(det.raw.image(evt, raw), title='det.raw.image(evt,raw)', figsize=(8,8), block_show=False, pos=(10,0))
          plot_image(det.raw.image(evt, cal), title='det.raw.image(evt,cal)', figsize=(8,8), block_show=False, pos=(350,0), vmin=0, vmax=5)
          plot_image(det.raw.image(evt, cal), title='det.raw.image(evt,cal)', figsize=(8,8), block_show=True,  pos=(700,0), vmin=-5, vmax=5, fname='img-my-calib.png')

    if isubtest & 16:
            vmin, vmax = 0,20
            evt = next(myrun.events())
            raw = det.raw.raw(evt) & 0x3fff
            peds = det.raw._pedestals()
            raw_peds = raw - peds[2,:]
            print(ndu.info_ndarr(raw_peds, 'raw - peds'))
            plot_image(det.raw.image(evt, raw_peds), title='det.raw.image(evt,raw_peds)', figsize=(8,8),\
                       block_show=True, pos=(10,10), vmin=vmin, vmax=vmax, fname='img-my-raw-peds.png')

    if isubtest & 32:
        print(ndu.info_ndarr(det.raw._pedestals(), 'det.raw._pedestals()'))
        print(ndu.info_ndarr(det.raw._gain(), 'det.raw._gain()'))
        print('det.raw._calibconst.keys():', det.raw._calibconst.keys())

        evt = next(myrun.events())
        #raw = det.raw.raw(evt) & 0x3fff
        cal = det.raw.calib(evt)
        #raw_peds = raw - peds[2,:]
        #print(ndu.info_ndarr(raw_peds, 'raw - peds'))
        print(ndu.info_ndarr(cal, 'cal'))

        t1_sec = time()
        a1 = det.raw._array(evt)
        dt1_sec = time()-t1_sec
        print(ndu.info_ndarr(a1, 'raw._array(evt)'))
        print('>>> time alg1: %0.6f s' % dt1_sec)

        t2_sec = time()
        a2 = det.raw._array_v2(evt)
        dt2_sec = time()-t1_sec
        print(ndu.info_ndarr(a2, 'raw._array_v2(evt)'))
        print('>>> time alg2: %0.6f s' % dt2_sec)

        print('a1==a2', a1==a2)

    if isubtest & 64:
        #print(ndu.info_ndarr(det.raw._pedestals(), 'det.raw._pedestals()'))
        #print(ndu.info_ndarr(det.raw._gain(), 'det.raw._gain()'))
        print('det.raw._calibconst.keys():', det.raw._calibconst.keys())
        #evt = next(myrun.events())
        #print(ndu.info_ndarr(det.raw.calib(evt), 'det.raw.calib(evt)'))
        import psana.detector.UtilsEpix10ka as ue

        if False:
          for iseg in range(4):
            cob=det.raw._seg_configs()[iseg].config
            print(f'== seg {iseg} cob.trbit {cob.trbit}') # [1 1 1 1] < per ASIC trbit in the panel, consisting off 4 ASICs
            #print(ndu.info_ndarr(cob.asicPixelConfig, '         cob.asicPixelConfig'))
            cbits = ue.cbits_config_epix10ka_v02(cob)
            #print(ndu.info_ndarr(cbits, 'cbits'))

        #store = ue.Storage_v02(det.raw) #, perpix=True) # , **kwa)

        if True:
            evt = next(myrun.events())
            #cal = det.raw.calib(evt)
            cal = ue.calib_epix10ka_v02(det.raw, evt) # **kwa
            print(ndu.info_ndarr(cal, 'cal'))


def issue_2026_04_15(args):
    """ISSUE: jungfrau 1M in xppc00125 run 77.
       REASON:
       FIX:
       Mona: You can try ued1015999 run 185. Here's a full frame image of one shot sent by UED.
       datinfo -k exp=ued1015999,run=185 -d epixquad1kfps
       datinfo -k exp=xppc00125,run=148 -d jungfrau1M
    """
    import os
    import numpy as np
    from psana import DataSource
    from psana.detector.UtilsGraphics import gr, fleximage, fleximagespec
    import psana.detector.NDArrUtils as ndu # info_ndarr, shape_nda_as_3d, reshape_to_3d # shape_as_3d, shape_as_3d
    #from time import sleep

    events = args.events
    isubtest = 0o7777 if args.subtest is None else int(args.subtest)

    if isubtest & 1: expname, runnum, detname = 'xppc00125', 148, 'jungfrau1M'
    if isubtest & 2: expname, runnum, detname = 'ued1015999', 185, 'epixquad1kfps' # gain mode FL

    amin, amax = None, None
    if isubtest & 1: amin, amax = 0, 15

    ds = DataSource(exp=expname, run=runnum, **{'max_events':events})
    run = next(ds.runs())
    det = run.Detector(detname)

    geo_meta = det.calibconst['geometry']
    if geo_meta is not None: print('geometry metadata:', geo_meta[1])

    peds = det.raw._pedestals()
    print(ndu.info_ndarr(peds, 'det.raw._pedestals()', last=10))

    if True:
        plot_image = True
        flimg = None
        for nevt,evt in enumerate(run.events()):
            raw = det.raw.raw(evt)
            print(ndu.info_ndarr(raw, '=== evt:%03d raw' % nevt, last=10))
            #arr = np.array(raw, dtype=np.float32) & 0x7fff - peds[2,:] if isubtest & 2 else raw
            arr = det.raw.calib(evt)
            #img = ndu.reshape_to_2d(raw)
            img = det.raw.image(evt, arr)

            print(ndu.info_ndarr(img, '             img', last=10))

            if plot_image:
                if flimg is None:
                    flimg = fleximagespec(img, h_in=8, w_in=12, amin=amin, amax=amax)
                    gr.plt.ion()
                title = 'evt %02d test image'%nevt
                #flimg.fig.suptitle(title, fontsize=16)
                gr.set_win_title(flimg.fig, titwin=title)
                flimg.update(img)
                gr.show(mode='DO NOT HOLD', pause_sec=1)
        if plot_image: gr.show()


def issue_2026_05_01(args):
    """ISSUE:
              datinfo -k exp=uedc00106,run=329 -d epixquad1kfps
              datinfo -k exp=ued1015980,run=1 -d epixquad1kfps

              ('epixquad1kfps', 'raw') : <class 'psana.detector.epix10ka.epix10ka_raw_3_0_1'>
       PROBLEM:
       FIX:
    """
    from psana import DataSource
    from time import time
    import sys
    import numpy as np
    from psana.detector.UtilsGraphics import gr, fleximage, fleximagespec
    import psana.detector.NDArrUtils as ndu

    events = args.events
    isubtest = 0o7777 if args.subtest is None else int(args.subtest)
    #expname, runnum, detname = ('ued1015980',   1, 'epixquad1kfps') if isubtest & 2 else\
    #                           ('uedc00106',  329, 'epixquad1kfps')

    expname, runnum, detname = 'uedc00106',  329, 'epixquad1kfps'

    ds = DataSource(exp=expname, run=runnum, **{'max_events':events})
    run = next(ds.runs())
    det = run.Detector(detname)

    #geo_meta = det.calibconst['geometry']
    #if geo_meta is not None: print('geometry metadata:', geo_meta[1])

    #peds = det.raw._pedestals()
    #print(ndu.info_ndarr(peds, 'det.raw._pedestals()', last=10))

    cbits = det.raw._cbits_config_detector()

    plot_image = True # True False
    flimg = None
    if isubtest is not None:
        for nevt,evt in enumerate(run.events()):
            raw = det.raw.raw(evt)
            print('==== evt: %03d' % nevt)
            print(ndu.info_ndarr(raw, '  raw'))

            t0_sec = time()
            cal = det.raw.calib(evt)
            print('  calib time: %.6f sec' % (time() - t0_sec))  # ~3ms
            print(ndu.info_ndarr(cal, '  cal'))

            if plot_image:
                imgarr = raw   if isubtest == 1 else\
                         cal   if isubtest == 2 else\
                         cbits if isubtest == 4 else\
                         raw

                #img=det.raw.image(evt, nda=raw)
                #img=det.raw.image(evt, nda=cal)
                img=det.raw.image(evt, nda=imgarr)
                if flimg is None:
                    flimg = fleximagespec(img, h_in=8, w_in=12, amin=None, amax=None)
                    gr.plt.ion()
                title = 'evt %02d test image'%nevt
                #flimg.fig.suptitle(title, fontsize=16)
                gr.set_win_title(flimg.fig, titwin=title)
                flimg.update(img)
                gr.show(mode='DO NOT HOLD', pause_sec=1)
        if plot_image: gr.show()


def issue_2026_05_04(args):
    """ISSUE: JWT example fro murali
       PROBLEM:
       FIX:
    """
    print('template')

    #!/usr/bin/env python3

    import os
    import json

    from requests import Session

    # Get the JWT from the environment
    jwt = os.environ["CALIB_JWT"]
    if not jwt:
        raise Exception("Cannot determine the JWT")

    session = Session()
    session.headers.update({"Authorization": "Bearer " + jwt })

    print("\033[0;31mGetting some calib data using the JWT\033[0m")
    ws_url = "https://psdm.slac.stanford.edu/ws-jwt/calib_ws/cdb_xpptut15/cspad_detnum1234/"
    r = session.get(ws_url)
    r.raise_for_status()
    print(json.dumps(r.json()))

    print("\033[0;31mMake sure we can edit calib information using the JWT\033[0m")
    ws_url = "https://psdm.slac.stanford.edu/ws-jwt/calib_ws/cdb_xpptut15/test_edit_privilege"
    r = session.get(ws_url)
    r.raise_for_status()
    print(json.dumps(r.json()))


def issue_2026_05_05(args):
    """ISSUE: command
              datinfo -k exp=tstx00117,run=333,dir=/sdf/data/lcls/drpsrcf/ffb/tst/tstx00117/xtc -d epixuhr3x2
              DOES NOT WORK, because det.raw.raw(evt) does not work
       PROBLEM:
       FIX:
    """
    from psana import DataSource
    from time import time
    import sys
    import numpy as np
    from psana.detector.UtilsGraphics import gr, fleximage, fleximagespec
    import psana.detector.NDArrUtils as ndu

    events = args.events
    isubtest = 0o7777 if args.subtest is None else int(args.subtest)

    expname, runnum, detname = 'tstx00117',  333, 'epixuhr3x2'

    #ds = DataSource(exp=expname, run=runnum, dir='/sdf/data/lcls/drpsrcf/ffb/tst/tstx00117/xtc', **{'max_events':events})
    ds = DataSource(exp=expname, run=runnum, **{'max_events':events})
    run = next(ds.runs())
    det = run.Detector(detname)

    #geo_meta = det.calibconst['geometry']
    #if geo_meta is not None: print('geometry metadata:', geo_meta[1])

    #peds = det.raw._pedestals()
    #print(ndu.info_ndarr(peds, 'det.raw._pedestals()', last=10))

    cbits = det.raw._cbits_config_detector()

    plot_image = True # True False
    flimg = None
    if isubtest is not None:
        for nevt,evt in enumerate(run.events()):
            print('==== evt: %03d' % nevt)
            raw = det.raw.raw(evt)
            cal = det.raw.calib(evt)
            print(ndu.info_ndarr(raw, '  raw'))
            print(ndu.info_ndarr(cal, '  cal'))

            if plot_image:
                imgarr = raw   if isubtest == 1 else\
                         cal   if isubtest == 2 else\
                         cbits if isubtest == 4 else\
                         raw

                #img = det.raw.image(evt)
                #img=det.raw.image(evt, nda=raw)
                #img=det.raw.image(evt, nda=cal)
                img=det.raw.image(evt, nda=imgarr)
                if flimg is None:
                    flimg = fleximagespec(img, h_in=8, w_in=12, amin=None, amax=None)
                    gr.plt.ion()
                title = 'evt %02d test image'%nevt
                #flimg.fig.suptitle(title, fontsize=16)
                gr.set_win_title(flimg.fig, titwin=title)
                flimg.update(img)
                gr.show(mode='DO NOT HOLD', pause_sec=1)
        if plot_image: gr.show()


def issue_2026_06_03(args):
    """ISSUE: testing JWT access to DB
       PROBLEM:
       FIX:
    original example from Murali:
      /sdf/home/m/mshankar/temp/calibjwt/calibcall.py

    make env CALIB_JWT using:
      source psana/psana/pscalib/calib/get_JWT_from_s3df.sh
    or
      source psana/psana/pscalib/calib/get_JWT_from_kerberos.sh
    then run this test:
      ./psana/psana/detector/test_issues_2026.py 11
    """
    import os
    import json

    from requests import Session

    # Get the JWT from the environment
    jwt = os.environ.get('CALIB_JWT', None)
    if not jwt:
        raise Exception('Cannot determine the JWT\n'\
                        +'Use command: source psana/psana/pscalib/calib/get_JWT_from_s3df.sh')
    session = Session()
    session.headers.update({'Authorization': 'Bearer ' + jwt })

    print('1. Test getting some calib data using the JWT:')
    ws_url = 'https://psdm.slac.stanford.edu/ws-jwt/calib_ws/cdb_xpptut15/cspad_detnum1234/'
    r = session.get(ws_url)
    r.raise_for_status()
    print(json.dumps(r.json()))

    print('\n2. Test we can edit calib information using the JWT:')
    ws_url = 'https://psdm.slac.stanford.edu/ws-jwt/calib_ws/cdb_xpptut15/test_edit_privilege'
    r = session.get(ws_url)
    r.raise_for_status()
    print(json.dumps(r.json()))

    print('\n3. Test passing query_string parameters using the JWT')
    ws_url = 'https://psdm.slac.stanford.edu/ws-jwt/calib_ws/cdb_xpptut15/cspad_0001'
    r = session.get(ws_url, params={'query_string': '{"run": 270, "ctype": "pixel_rms"}'})
    r.raise_for_status()
    print(json.dumps(r.json()))

    print('\n4. DOES NOT WORK - Test passing query parameters using the JWT')
    ws_url = 'https://psdm.slac.stanford.edu/ws-jwt/calib_ws/cdb_xpptut15/cspad_0001'
    #r = session.get(ws_url, params={'query': {"run": 270, "ctype": "pixel_rms"}})
    r = session.get(ws_url, params={'query': {"run": 270, "ctype": "pedestals"}})
    r.raise_for_status()
    print(json.dumps(r.json()))

    print("\n5. Test getting a list of databases")
    ws_url = "https://psdm.slac.stanford.edu/ws-jwt/calib_ws/"
    r = session.get(ws_url);
    r.raise_for_status()
    print(json.dumps(r.json()))

    print("\nTest getting a list of collections")
    ws_url = "https://psdm.slac.stanford.edu/ws-jwt/calib_ws/cdb_xpptut15/"
    r = session.get(ws_url);
    r.raise_for_status()
    print(json.dumps(r.json()))

    print("\n6. Test access without any paramaters")
    ws_url = "https://psdm.slac.stanford.edu/ws-jwt/calib_ws/cdb_cspad_0001/cspad_0001"
    r = session.get(ws_url)
    r.raise_for_status()
    print('len of json: %d' % len(r.json()))
    print(json.dumps(r.json())[:1000])

    print("\n7. Test host")
    ws_url = "https://psdm.slac.stanford.edu/ws-jwt/calib_ws/cdb_cspad_0001/cspad_0001"
    r = session.get(ws_url, params={"host": "psanagpu113"})
    r.raise_for_status()
    print('len of json: %d' % len(r.json()))
    print(json.dumps(r.json())[:1000])

    print("\n8. DOES NOT WORK - Try to pass integer as raw parameter")
    ws_url = "https://psdm.slac.stanford.edu/ws-jwt/calib_ws/cdb_cspad_0001/cspad_0001"
    r = session.get(ws_url, params={"run": 2})
    r.raise_for_status()
    print('len of json: %d' % len(r.json()))
    print(json.dumps(r.json()))

    print("\n9. DOES NOT WORK - Integer to pass run as string")
    ws_url = "https://psdm.slac.stanford.edu/ws-jwt/calib_ws/cdb_cspad_0001/cspad_0001"
    r = session.get(ws_url, params={"run": "2"})
    r.raise_for_status()
    print('len of json: %d' % len(r.json()))
    print(json.dumps(r.json()))

    print("\n10. Test query_string again using the JWT")
    ws_url = "https://psdm.slac.stanford.edu/ws-jwt/calib_ws/cdb_cspad_0001/cspad_0001"
    r = session.get(ws_url, params={"query_string": '{"run": 2}'})
    r.raise_for_status()
    print('len of json: %d' % len(r.json()))
    print(json.dumps(r.json()))

    print('\n11. Test access to documents using the JWT')
    ws_url = 'https://psdm.slac.stanford.edu/ws-jwt/calib_ws/cdb_cspad_0001/cspad_0001'
    r = session.get(ws_url, params={'query_string': '{"ctype": "pedestals"}'}) # WORKS
    #r = session.get(ws_url, params={'query': {"ctype": "pedestals"}})         # DOES NOT WORK
    r.raise_for_status()
    print(json.dumps(r.json())[:1000])

    print('\n12. Test json using the JWT')
    ws_url = "https://psdm.slac.stanford.edu/ws-jwt/calib_ws/cdb_xpptut15/cspad_0001"
    r = session.get(ws_url, json={"run": 270, "ctype": "pedestals"})
    r.raise_for_status()
    print(json.dumps(r.json())[:1000])

    print("\n13. Test put JSON into a collection")
    ws_url = "https://psdm.slac.stanford.edu/ws-jwt/calib_ws/cdb_testdet_1234/testcoll/"
    r = session.post(ws_url, json={"Hello": "World"})
    r.raise_for_status()
    print(len(r.json()))

    ws_url = "https://psdm.slac.stanford.edu/ws-jwt/calib_ws/cdb_testdet_1234/testcoll"
    r = session.get(ws_url)
    r.raise_for_status()
    ins_doc = r.json()[0]
    print(ins_doc)

    print("\n14. Test update an existing object")
    ws_url = "https://psdm.slac.stanford.edu/ws-jwt/calib_ws/cdb_testdet_1234/testcoll/" + ins_doc["_id"]
    r = session.put(ws_url, json={"Hello": "World 2"})
    r.raise_for_status()
    print(r.json())

    print("\n16. Test query after update")
    ws_url = "https://psdm.slac.stanford.edu/ws-jwt/calib_ws/cdb_testdet_1234/testcoll"
    r = session.get(ws_url)
    r.raise_for_status()
    ins_doc = r.json()[0]
    print(ins_doc)

    print("\n17. Test delete an existing object")
    ws_url = "https://psdm.slac.stanford.edu/ws-jwt/calib_ws/cdb_testdet_1234/testcoll/" + ins_doc["_id"]
    r = session.delete(ws_url)
    r.raise_for_status()
    print(r.json())

    ws_url = "https://psdm.slac.stanford.edu/ws-jwt/calib_ws/cdb_testdet_1234/testcoll"
    r = session.get(ws_url)
    r.raise_for_status()
    print(r.json())

    print("\n18. Test put binary data into a GridFS object")
    ws_url = "https://psdm.slac.stanford.edu/ws-jwt/calib_ws/cdb_testdet_1234/gridfs/"
    with open("data.txt", "rb") as f:
        data = f.read()
        r = session.post(ws_url, data=data, headers={"Content-Type": "application/octet-stream"})
        r.raise_for_status()
        insfile = r.json()
        print('type(insfile):', type(insfile))
        print('str(insfile): ', str(insfile))

        ws_url = "https://psdm.slac.stanford.edu/ws-jwt/calib_ws/cdb_testdet_1234/gridfs/" + insfile["_id"]
        r = session.get(ws_url)
        r.raise_for_status()
        print(r.text)

        ws_url = "https://psdm.slac.stanford.edu/ws-jwt/calib_ws/cdb_testdet_1234/gridfs/" + insfile["_id"]
        print("Delete the GridFS object")
        r = session.delete(ws_url)
        r.raise_for_status()
        print(r.json())

    print("\n19. Test delete db")
    #ws_url = "https://psdm.slac.stanford.edu/ws-jwt/calib_ws/cdb_epixuhr3x2_000001"
    ws_url = "https://psdm.slac.stanford.edu/ws-jwt/calib_ws/cdb_mfx101628626"
    r = session.delete(ws_url)
    r.raise_for_status()
    print(r.json())


def issue_2026_07_01(args):
    """ISSUE: Mona - epixquad1kfps ghost pixels. exp=ued1015980,run=5 (also 6 and 7).
       PROBLEM:
       FIX:
       datinfo -k exp=ued1015980,run=5 -d epixquad1kfps
    """
    import numpy as np
    from psana.detector.NDArrUtils import info_ndarr
    from psana import DataSource
    from psana.detector.UtilsGraphics import gr, fleximage, fleximagespec
    import psana.detector.UtilsEpix10ka as ue

    isubtest = 0o7777 if args.subtest is None else int(args.subtest)

    dskwargs={'exp': 'ued1015980', 'run': 5, 'max_events': 100000}
    ds = DataSource(**dskwargs)
    run = next(ds.runs())
    logger.info('\n%s runnum %d %s' % (20*'=', run.runnum, 20*'='))
    det = run.Detector('epixquad1kfps')
    flimg = None
    plot_image = True

    for ievt, evt in enumerate(run.events()):
        if ievt<10:
            raw = det.raw.raw(evt)
            print(info_ndarr(raw, 'ev: %03d raw' % ievt))
            if det.raw._store_ is None:
                clb = det.raw.calib(evt)
            store = det.raw._store_

            if plot_image:
                igr = ue.grindex_array(raw, gbit=det.raw._data_gain_bitnum)
                print(info_ndarr(igr,  '    XXX igr:'))
                print('    XXX igr.sum()', igr.sum(),\
                      '    max(igr)', np.max(igr),\
                      '    min(igr)', np.min(igr))

                nda = raw
                msg = None
                if isubtest == 0:
                    msg = 'raw'
                elif isubtest == 1:
                    nda = igr
                    msg = 'gain range index'
                elif isubtest == 2:
                    msg = 'peds[0,:] HIGH gain'
                    nda = store.peds[0,:]
                elif isubtest == 3:
                    msg = 'peds HIGH-LOW'
                    nda = store.peds[0,:] - store.peds[1,:]
                elif isubtest == 4:
                    msg = 'gfac[0,:] HIGH gain'
                    nda = store.gfac[0,:]
                elif isubtest == 5:
                    msg = 'gfac HIGH-LOW'
                    nda = store.gfac[0,:] - store.gfac[1,:]
                elif isubtest == 6:
                    msg = 'raw & data_bits'
                    nda = raw & det.raw._data_bit_mask

                print('    XXX plot %s' % msg)
                img = det.raw.image(evt, nda=nda)

                if flimg is None:
                    flimg = fleximagespec(img, h_in=10, w_in=14) # , amin=amin, amax=amax)
                    #gr.plt.ion()
                title = 'evt %02d test image'%ievt
                #flimg.fig.suptitle(title, fontsize=16)
                gr.set_win_title(flimg.fig, titwin=title)
                flimg.update(img)
                gr.show(mode='DO NOT HOLD', pause_sec=1)
    if plot_image: gr.show()


def issue_2026_07_08(args):
    """ISSUE: - gabriel cm correction for epix100 needs in 3d array....
       PROBLEM:
       FIX:
       datinfo -k exp=mfx101572426,run=8 -d epix100_0
    """
    import psana
    import psana.detector.NDArrUtils as ndu

    exp: str = "mfx101572426"
    run_num = 8
    detname = "epix100_0"
    ds = psana.DataSource(exp=exp, run=run_num)
    run = next(ds.runs())
    det = run.Detector(detname)
    evt = next(run.events())

    calib_cm = det.raw.calib(evt, cmpars=(0,7,100,10))
    print(ndu.info_ndarr(calib_cm, '  calib_cm'))


def issue_2026_07_23(args):
    """ISSUE:
              datinfo -k exp=ascdaq123,run=578 -d epixuhr3x2
       PROBLEM:
       FIX:
    """
    from psana import DataSource
    from time import time
    import sys
    import numpy as np
    from psana.detector.UtilsGraphics import gr, fleximage, fleximagespec
    import psana.detector.NDArrUtils as ndu

    events = args.events
    isubtest = 0o7777 if args.subtest is None else int(args.subtest)

    expname, runnum, detname = 'ascdaq123', 578, 'epixuhr3x2'

    ds = DataSource(exp=expname, run=runnum, **{'max_events':events})
    run = next(ds.runs())
    det = run.Detector(detname)

    #peds = det.raw._pedestals()
    #print(ndu.info_ndarr(peds, 'det.raw._pedestals()', last=10))

    cbits = det.raw._cbits_config_detector()

    plot_image = False # True # True False
    flimg = None
    if isubtest is not None:
        for nevt,evt in enumerate(run.events()):
            print('==== evt: %03d' % nevt)
            raw = det.raw.raw(evt)
            cal = det.raw.calib(evt)
            print(ndu.info_ndarr(raw, '  raw'))
            print(ndu.info_ndarr(cal, '  cal'))

            if plot_image:
                imgarr = raw   if isubtest == 1 else\
                         cal   if isubtest == 2 else\
                         cbits if isubtest == 4 else\
                         raw

                #img = det.raw.image(evt)
                #img=det.raw.image(evt, nda=raw)
                #img=det.raw.image(evt, nda=cal)
                img=det.raw.image(evt, nda=imgarr)
                if flimg is None:
                    flimg = fleximagespec(img, h_in=8, w_in=12, amin=None, amax=None)
                    gr.plt.ion()


def issue_2026_07_25(args):
    """ISSUE: 2026-07-25 1:50 PM O'Grady, Paul Christopher
       Yanwen Sun  [8:38 PM]
       one experiment is xppx49520 which is lcls run 20, the other is xpp101570426 lcls run 26 (edited)
       christopher o'grady  [1:50 PM]
       OK, so I am guessing the precise question you would like @Mikhail
       to answer is 'what are the differences between the default psana masks for a jungfrau 1M
       in xppx49520 (psana1, 2022) and xpp101570426 (psana2, 2026)'?
       REASON:
       FIX:

       datinfo -k exp=xpp101570426,run=26 -d jungfrau1M
    """
    import os
    import numpy as np
    from psana import DataSource
    from psana.detector.UtilsGraphics import gr, fleximage, fleximagespec
    import psana.detector.NDArrUtils as ndu # info_ndarr, shape_nda_as_3d, reshape_to_3d # shape_as_3d, shape_as_3d
    #from time import sleep

    events = 5

    ds = DataSource(exp='xpp101570426', run=26, **{'max_events':events})
    run = next(ds.runs())
    det = run.Detector('jungfrau1M')

    peds = det.raw._pedestals()
    mask = det.raw._mask();
    mask_default = det.raw._mask_default()
    mask_calib_or_default = det.raw._mask_calib_or_default()
    mask_edges = det.raw._mask_edges(edge_rows=0, edge_cols=0)
    mask_center = det.raw._mask_center()
    #mask_neighbors = det.raw._mask_neighbors(mask_default)
    stat = det.raw._status() #; stat.shape = (3*512, 1024)
    mask_stat = det.raw._mask_from_status(gain_range_inds=(0,)) #; mask_stat.shape = (512, 1024)
    print(ndu.info_ndarr(peds,                  'XXX peds', last=10))
    print(ndu.info_ndarr(stat,                  'XXX stat', last=10))
    print(ndu.info_ndarr(mask_stat,             'XXX _mask_stat', last=10))
    print(ndu.info_ndarr(mask_default,          'XXX _mask_default', last=10))
    print(ndu.info_ndarr(mask_calib_or_default, 'XXX _mask_calib_or_default', last=10))
    print(ndu.info_ndarr(mask_edges,            'XXX _mask_edges', last=10))
    print(ndu.info_ndarr(mask_center,           'XXX _mask_center', last=10))
    #print(ndu.info_ndarr(mask_neighbors,        'XXX _mask_neighbors', last=10))
    print(ndu.info_ndarr(mask,                  'XXX _mask', last=10))

    plot_image = True # False

    if True:
        flimg = None
        for nevt,evt in enumerate(run.events()):
            #if nevt>events-1: break
            raw   = det.raw.raw(evt)

            print('=== evt:%03d'%nevt)
            print(ndu.info_ndarr(raw, '=== evt:%03d raw' % nevt, last=10))
            img = raw[0,:]

            mask = det.raw._mask();
            print(ndu.info_ndarr(mask, 'XXX _mask', last=10))
            #img = mask

            print(ndu.info_ndarr(img, '            img', last=10))

            if plot_image:
                if flimg is None:
                    flimg = fleximagespec(img, h_in=7, w_in=20)
                    gr.plt.ion()
                #print('    image:', img.shape)
                title = 'evt %02d test image'%nevt
                #flimg.fig.suptitle(title, fontsize=16)
                gr.set_win_title(flimg.fig, titwin=title)
                flimg.update(img)
                gr.show(mode='DO NOT HOLD', pause_sec=1)
        if plot_image: gr.show()


def issue_2026_07_31(args):
    """ISSUE: crash for Detector(..., status=False)
              datinfo -k exp=xpp101570426,run=26 -d jungfrau1M
       PROBLEM:
       FIX:
    """
    import psana
    import psana.detector.NDArrUtils as ndu
    exp = "xpp101570426"
    run = 26
    max_evt = 100
    ds = psana.DataSource(exp=exp, run=run, max_events=max_evt)
    myrun = next(ds.runs())
    det = myrun.Detector('jungfrau1M', status=False)
    evt = next(myrun.events())
    cal = det.raw.calib(evt)
    print(ndu.info_ndarr(cal, '  cal'))


def issue_2026_08_13():
    """ISSUE: 2026-08-13 6:35 PM Shankar, Murali
              code example to get kerberos ticket
       REASON:
       FIX:
    """
    import sys
    import json
    from krtc import KerberosTicket
    try:
        krbheaders = KerberosTicket("HTTP@pswww.slac.stanford.edu").getAuthHeaders()
        print(json.dumps(krbheaders, indent=2))
    except Exception as e:
        print("Exception getting a Kerberos header from the server:", e)


def issue_2026_08_19():
    """ISSUE: for Murali
       curl -s "https://psdm.slac.stanford.edu/ws-kerb/calib_ws/cdb_detnames/epixuhr3x2/"
       lcls2/psana/psana/detector/test_issues_2026.py 17 -s3
       REASON:
       FIX:
    """
    import json
    from krtc import KerberosTicket
    import requests as req
    url = 'https://psdm.slac.stanford.edu/ws-kerb/calib_ws/cdb_detnames/epixuhr3x2/'
    doc = {'long': 'epixuhr3x2_0050528256-2522015926796331009-14051230972882189825', 'short': 'epixuhr3x2_000001', 'seqnumber': 1, 'uid': 'dubrovin', 'host': 'sdfiana023', 'cwd': '/sdf/home/d/dubrovin/LCLS/con-lcls2/lcls2', 'time_sec': 1787157647.8339636, 'time_stamp': '2026-08-19T09:40:47-0700'}
    krbheaders = KerberosTicket("HTTP@pswww.slac.stanford.edu").getAuthHeaders()
    print(json.dumps(krbheaders, indent=2))
    for i in range(3):
        print('\n==== loop %d' % i)
        resp = req.post(url, headers=krbheaders, json=doc)
        print(f'resp: {resp.text}')


def issue_2026_08_25(args):
    """ISSUE: for Murali access to DB with kerberos
       curl -s "https://psdm.slac.stanford.edu/ws-kerb/calib_ws/cdb_testdet_1234"
       REASON:
       FIX:
    """
    isubtest = 0 if args.subtest is None else int(args.subtest)
    print(f'isubtest: {isubtest}'
          '\n == 0 -     new low level code with req.post / req.get / req.delete - kerberos ONLY'
          '\n == 1 - current low level code with req.post / req.get / req.delete - kerberos ONLY'
          '\n == 2 - wu.post(ws_url, data=d) / wu.get / wu.delete_cmd - for JWT OR kerberos'
          '\n == 3 - wu.add_data(dbname, data) / wu.get_data_for_id(dbname, id)'
          '\n == 10- DOES NOT WORK - vers new low level code with req.post / req.get / req.delete - kerberos ONLY'
          '\n'
          )

    import numpy as np
    import psana.pscalib.calib.MDBWebUtils as wu
    from psana.detector.NDArrUtils import info_ndarr
    req, cc, io, mu, jsonmet= wu.req, wu.cc, wu.io, wu.mu, wu.jsonmet

    def get_headers():
        headers = dict(cc.krbheaders())
        headers['Content-Type'] = 'application/octet-stream'
        print(f'get_headers:\n {jsonmet.dumps(headers, indent=2)}')
        return headers

    dbname = 'cdb_testdet_1234'
    ws_url = f'https://psdm.slac.stanford.edu/ws-kerb/calib_ws/{dbname}/gridfs/'
    print("\n18a. Test put / get / delete ndarray data into a GridFS urs: {ws_url}")

    nda = 10. + 2.*np.random.standard_normal(size=(8, 1, 336, 576)).astype(dtype=np.float32)
    print(info_ndarr(nda, 'input nda:', last=5))
    data = nda
    doc = {'data_type':'ndarray', 'data_dtype':nda.dtype, 'data_shape':str(nda.shape)}

    id = None
    if True:
        print(f'\nADD np.array to GridFS  isubtest:{isubtest}')
        print(f'post url: {ws_url}')

        r = None
        if isubtest == 0:
            b = io.BytesIO()
            np.save(b, nda)
            b.seek(0)
            r = req.post(ws_url, headers=cc.krbheaders(), data=b.read())

        elif isubtest == 1:
            b = io.BytesIO(mu.encode_data(data))
            r = req.post(ws_url, headers=cc.krbheaders(), data=b.read()) #, json=dict(doc))

        elif isubtest == 2:
            b = io.BytesIO(mu.encode_data(data))
            r = wu.post(ws_url, data=b.read())

        elif isubtest == 3:
            id = wu.add_data('cdb_testdet_1234', data) #, **kwa)

        elif isubtest == 10: # DOES NOT WORK
            b = io.BytesIO(nda.tobytes())
            r = req.post(ws_url, headers=cc.krbheaders(), data=b.read())

        if r is not None:
            print(f'>>> post resp: {r.text}')
            id = r.json().get('_id',None)
        print(f'id: {id}')


    if True:
        print(f'\nGET np.array from GridFS  isubtest:{isubtest}')
        r = None
        nda_out = None
        url = ws_url+id
        query = None
        print(f'get url: {url}')
        if isubtest == 0:
            r = req.get(url, query, timeout=180, headers=cc.krbheaders()) # requests.Response Object
            b = io.BytesIO(r.content)
            b.seek(0)
            nda_out = np.load(b)

        elif isubtest == 1:
            r = req.get(url, query, timeout=180, headers=cc.krbheaders())
            nda_out = mu.object_from_data_string(r.content, doc)

        elif isubtest == 2:
            r = wu.get(url)
            nda_out = mu.object_from_data_string(r.content, doc)

        elif isubtest == 3:
            r = wu.get_data_for_id(dbname, id) # , **kwa) s = resp.content
            nda_out = mu.object_from_data_string(r.content, doc)

        if isubtest == 10:
            r = req.get(url, query, timeout=180, headers=cc.krbheaders()) # requests.Response Object
            b = io.BytesIO(r.content)
            b.seek(0)
            nda_out = np.load(b)

        r.raise_for_status()
        print(f'resp.ok: {r.ok}')
        print(info_ndarr(nda_out, 'output nda:', last=5))
        print(f'input and output ARRAYS ARE EQUAL: {np.array_equal(nda, nda_out)}')

    if True:
        print(f'\nDELETE the GridFS object  isubtest:{isubtest}')
        url = ws_url+id
        print(f'delete url: {url}')
        if isubtest in (0,1):
             r = req.delete(url, headers=cc.krbheaders())

        elif isubtest == 2:
             r = wu.delete_cmd(url)

        elif isubtest == 3:
            r = wu.delete_data(dbname, id) #, **kwa)

        r.raise_for_status()
        print(f'resp.ok: {r.ok}')


def issue_2026_08_31(args):
    """ISSUE: delete_document_and_data
       curl -s "https://psdm.slac.stanford.edu/ws/calib_ws/cdb_epixuhr3x2_000001/epixuhr3x2_000001"
       PROBLEM:
       FIX:
    """
    print('delete_document_and_data')

    #import psana.pscalib.calib.CalibConstants as cc
    #r = wu.delete_document_and_data(dbname, colname, doc_id)

    #uri = f'{cc.URL.rstrip("/")}/{dbname}/{colname}'
    #ldocs = find_docs(dbname, colname, query=query_id_pro({"_id":doc_id}))
    #r = req.get(uri, params={"query_string": query_string})

    import requests as req
    from krtc import KerberosTicket

    dbname, colname, doc_id = 'cdb_epixuhr3x2_000001', 'epixuhr3x2_000001', '6a959fe443d697f99e4a8eca'
    uri = f'https://psdm.slac.stanford.edu/ws/calib_ws/{dbname}/{colname}'

    query = None
    print(f'\nTEST 1 WORKS: find_docs uri: {uri} query: {str(query)}')
    #krbh = KerberosTicket('HTTP@pswww.slac.stanford.edu').getAuthHeaders()
    #r = req.get(uri, params=query, timeout=180, headers=krbh)
    r = req.get(uri, params=query, timeout=180)
    docs = r.json()
    print(f'resp:{docs}')

    doc_id = docs[0]['_id']

    query = {'_id': f'ObjectId({doc_id})'}
    query_string=str(query).replace("'",'"')
    print(f'\nTEST 2 WORKS: find_docs uri: {uri} query: {str(query)}')
    r = req.get(uri, params={"query_string": query_string})
    print(f'resp:{r.json()}')

    from bson.objectid import ObjectId
    query = {"_id": ObjectId(doc_id)}
    print(f'\nTEST 3 DOES NOT WORK: find_docs uri: {uri} query: {str(query)}')
    krbh = dict(KerberosTicket('HTTP@pswww.slac.stanford.edu').getAuthHeaders())
    krbh['Content-Type'] = 'application/octet-stream'
    r = req.get(uri, params=query, headers=krbh)
    print(f'resp:{r.json()}')


def issue_2026_09_08(args):
    """ISSUE:
       curl -s "https://pswww.slac.stanford.edu/ws/calib_ws/cdb_mfx101628626/epixuhr3x2_000004"
       It works with query as a string, but DOES NOT work with regular query: {'detector': 'epixuhr3x2_000004', 'run': {'$lte': 163}}
       PROBLEM:
       FIX:
    """
    #from json import json as jsonmeth
    #from krtc import KerberosTicket
    #krbh = dict(KerberosTicket('HTTP@pswww.slac.stanford.edu').getAuthHeaders())
    import requests as req
    query = {'detector': 'epixuhr3x2_000004', 'run': {'$lte': 163}, 'ctype':'pedestals'}
    print(f'query: {query}')
    uri = 'https://pswww.slac.stanford.edu/ws/calib_ws/cdb_mfx101628626/epixuhr3x2_000004'
    r = req.get(uri, json=query, timeout=180)#, headers=krbh)
    print(f'uri: {uri}\n')
    ldocs = r.json()
    s = '\n\n  '.join([str(d) for d in ldocs])
    print(f'resp\n\n{s}')


def issue_2026_09_09(args):
    """ISSUE: Philip, datinfo -k exp=ascdaq123,run=578 > 'time_stamp': '1990-02-24T19:38:34-0800'
       PROBLEM: exp='ascdaq123', run=578  run.timestamp : 20466009406593865 -> 1990-02-24T19:38:34
       FIX:
    """
    from psana import DataSource
    from psana.detector.utils_psana import seconds, timestamp_run
    ds = DataSource(exp='ascdaq123', run=578)
    run = next(ds.runs())
    print('run.timestamp LCLS2 int: %d > epoch unix sec: %.6f > %s' % (run.timestamp, seconds(run.timestamp), timestamp_run(run)))
    print('ds.timestamps:', str(ds.timestamps))


def issue_2026_09_21(args):
    """ISSUE: Philip, calib for epixuhr3x2
              datinfo -k exp=mfx101628626,run=163 -d epixuhr3x2
       PROBLEM:
       FIX:
    """
    import psana.detector.NDArrUtils as ndu
    ds,run,det = ds_run_det(exp='mfx101628626', run=163, detname='epixuhr3x2', **{'max_events':10})
    #evt = next(run.events())
    for i,evt in enumerate(run.events()):
      print(f'Event# {"%03d"%i}')
      raw = det.raw.raw(evt)
      print(ndu.info_ndarr(det.raw.raw(evt), '  raw'))
      cal = det.raw.calib(evt)
      print(ndu.info_ndarr(cal, '  cal'))

def issue_2026_10_05(args):
    """ISSUE: Mona issue: https://github.com/slac-lcls/lcls2/issues/161?
              datinfo -k exp=mfx101555026,run=13 -d jungfrau
              jungfrau                | jungfrau  | config    | 0_3_0
              jungfrau                | jungfrau  | raw       | 0_2_0
       PROBLEM:
       FIX:
    """
    from psana import DataSource
    ds = DataSource(exp='mfx101555026', run=13, max_events=20)
    run = next(ds.runs())
    det = run.Detector("jungfrau")
    raw = det.raw
    evt = next(evt for evt in run.events() if raw.raw(evt) is not None)
    assert raw._odc is None
    image = raw.calib(evt, cversion=3, cmpars=(7, 3, 200, 10))
    assert image is not None
    print("effective cversion:", raw._odc.cversion)  # 3
    print("cached cmpars:", raw._odc.cmps)


def issue_2026_10_07(args):
    """datinfo -k exp=rix101607226,run=22 -d c_epixm
       c_epixm             | epixm320   | config    | 1_0_0
       c_epixm             | epixm320   | raw       | 0_1_0
    """
    from psana import DataSource
    from psana.detector.NDArrUtils import info_ndarr
    from psana.detector.UtilsGraphics import gr, fleximage

    ds = DataSource(exp='rix101607226', run=22, max_events=5) #,dir='/reg/neh/operator/tstopr/data/drp/tst/tstx00417/xtc/')
    orun = next(ds.runs())
    det = orun.Detector('c_epixm')
    print(f'in issue_2026_10_07') # OR {sys._getframe().f_code.co_name}')

    flimg = None

    if False:
        calibconst = det.calibconst #['pedestals'][0]
        print('calibconst.keys():', calibconst.keys())
        geo = det.raw._det_geo()
        print('geo.shape3d:', geo.shape3d())
        peds = det.raw._pedestals()
        print(info_ndarr(peds, 'peds'))

        #step_value = orun.Detector('step_value')
        #step_docstring = orun.Detector('step_docstring')        sconfs = det.raw._seg_configs()
        print('\ndet.raw._seg_configs():', sconfs) # {0: <psana.container.Container object at 0x7f93260f61f0>}
        #print('\ndir(det.raw._seg_configs()):', dir(sconfs))
        print('\nsconfs.keys():', sconfs.keys())

        for k,v in det.raw._seg_configs().items():
            cob = v.config
            print('dir(cob) w/o underscores:', [v for v in tuple(dir(cob)) if v[0]!='_'])
            print('  cob.step', cob.step)
            print('  cob.startCol', cob.startCol)
            print('  cob.endCol', cob.endCol)
            print('  cob.currentAsic', cob.currentAsic)
            print('  cob.CompTH_ePixM', cob.CompTH_ePixM)
            print('  cob.Precharge_DAC_ePixM', cob.Precharge_DAC_ePixM)

    for nstep, step in enumerate(orun.steps()):
        print(f'\n==== step: {nstep}') # , step_value(step), step_docstring(step))
        for nevt,evt in enumerate(step.events()):
            #if nevt==3: print('evt3 nstep:', nstep, ' step_value:', step_value(evt), ' step_docstring:', step_docstring(evt))
            print(f'== evt: {nevt}')
            print(info_ndarr(det.raw.raw(evt),   '     raw:'))
            print(info_ndarr(det.raw.calib(evt), '   calib:')) #, version=2), '   calib:'))

        if False:
            img = det.raw.image(evt)
            print(info_ndarr(img, 'image'))

            if flimg is None:
               flimg = fleximage(img, arr=None, h_in=5, w_in=10, nneg=1, npos=3)
            gr.set_win_title(flimg.fig, titwin='Event %d' % nevt)
            flimg.update(img, arr=None)
            gr.show(mode='DO NOT HOLD')
        #gr.show()

def issue_2026_10_15(args):
    """ISSUE: https://github.com/slac-lcls/lcls2/issues/186
              Stefano - SegGeometryJungfrauV2.pix_area_arr is unusable
       PROBLEM: it was sp.x_psize_um = np.arange(sp._cols)*sp._pixs
                       sp.y_psize_um = np.arange(sp._rows)*sp._pixs
       FIX: fixed as   sp.x_psize_um = np.ones(sp._cols)*sp._pixs
                       sp.y_psize_um = np.ones(sp._rows)*sp._pixs
    """
    from psana.pscalib.geometry.SegGeometryJungfrauV2 import SegGeometryJungfrauV2
    s = SegGeometryJungfrauV2(use_wide_pix_center=True)
    s.make_pixel_size_arrs()
    print(s.x_psize_um[:6])          # [0 75 150 225 300 375]
    print(s.pix_area_arr.min(), s.pix_area_arr.max())
    print((s.pix_area_arr == 1.0).sum(), s.pix_area_arr.size)

def issue_2026_10_18(args):
    """ISSUE: https://github.com/slac-lcls/lcls2/issues/190
              Stefano - SegGeometryEpixUHR3x2V1.make_pixel_coord_arrs(), wide-pixel-center flavour
            x_asic_1[1]  -= sp._offsw  # WRONG INDICES [1]
            x_asic_2[1]  -= sp._offsw
       FIX: indices changed to [0]
            x_asic_1[0]  -= sp._offsw
            x_asic_2[0]  -= sp._offsw
    """
    import numpy as np
    from psana.pscalib.geometry.SegGeometryStore import sgs
    import psana.pscalib.geometry.SegGeometryEpixUHR3x2V1 as U
    print(U.epixuhr3x2_wpc.x_arr_um[190:195], U.epixuhr3x2_wpc.x_arr_um[381:387])   # problem 1
    a = sgs.Create(segname='EPIXUHR3X2:V1', use_wide_pix_center=True)
    b = sgs.Create(segname='EPIXUHR3X2:V1', use_wide_pix_center=False)
    print(a is b, b.use_wide_pix_center)                                            # problem 2: True True


def issue_2026_10_24(args):
    """ISSUE: https://github.com/slac-lcls/lcls2/issues/234
              after lcls2_091526 find no calibration constants for the archon in rix101214125. det.raw.calib then raises KeyError: 'pedestals'.
       datinfo -k exp=rix101214125,run=352 -d archon
       det_dark_proc -k exp=rix101214125,run=325 -d archon -o work -n10000 -D
       det_dark_proc -k exp=rix101214125,run=113 -d archon -o work -n10000 -D
       det_dark_proc -k exp=rix101214125,run=7   -d archon -o work -n10000 -D
       dark data for runs 28, 46 138 are missing in
          /sdf/data/lcls/ds/rix/rix101214125/xtc/
       FIX: re-calibrate dark constants for new detector name for exp=rix101214125,run=7,113,325
    """
    import traceback
    from psana import DataSource
    import psana.pscalib.calib.MDBWebUtils as wu
    from psana.detector.NDArrUtils import info_ndarr
    ds = DataSource(exp='rix101214125', run=352)
    run = next(ds.runs())
    uid = run.dsparms.configinfo_dict['archon'].uniqueid      # 'archon_1'
    det = run.Detector('archon')
    print('CALIBCONST_KEYS', sorted(det.raw._calibconst.keys()))
    print('CALIBCONST_INFO', det.raw._info_calibconst())
    print('PRO_DETECTOR_NAME', repr(wu.pro_detector_name(uid)))
    for ievt,evt in enumerate(run.events()):
        if det.raw.raw(evt) is None:
            continue
        else:
            print(info_ndarr(det.raw.raw(evt), 'ev: %03d raw' % ievt))
        try:
            c = det.raw.calib(evt)
            print('CALIB_OK', (c.shape, str(c.dtype)))
            im = det.raw.image(evt)
            print('IMAGE_OK', (im.shape, str(im.dtype)))
        except Exception as e:
            print('CALIB_EXC', repr(e))
            traceback.print_exc()
        break


def issue_2026_11_04(args):
    """ISSUE:
             datinfo -k exp=rix102087527,run=42 -d alvium3rix1
             det_dark_proc -k exp=rix102087527,run=42 -d alvium3rix1 -o work1 -n10000 [-D]
       PROBLEM: new detector type epics2d
       FIX: add psana/detector/alvium.py renamed to epics2d.py, includes axis and update detectors.py
    """
    from psana.detector.NDArrUtils import info_ndarr
    ds,run,det = ds_run_det(exp='rix102087527', run=42, detname='alvium3rix1', max_events=5) # **kwa)
    for ievt,evt in enumerate(run.events()):
        print(info_ndarr(det.raw.raw(evt),   'ev: %03d raw' % ievt))
        print(info_ndarr(det.raw.calib(evt), '      calib'))

def issue_2026_11_16(args):
    """ISSUE: https://github.com/slac-lcls/lcls2/pull/315
             #datinfo -k exp=rixx1017523,run=590 -d archon
             #datinfo -k exp=rix101214125,run=138 -d archon
             datinfo -k exp=rixx1017523,run=590 -d archon
             datinfo -k exp=rix101220325,run=35 -d archon -t DR  # grabs constants from other experiment
               pedestals    from exp:rix101214125 run:0138 shape:(1, 4800) size:4800 dtype:float64
                            [8.257974e+03 8.014695e+03 9.335470e+02 1.000000e+00 2.385604e+03...]
       PROBLEM:
       FIX:
    """
    # public archon data, 2D run 466
    from psana import DataSource
    from psana.detector.NDArrUtils import info_ndarr
    #ds = DataSource(exp='rixx1017523', run=466, dir='/sdf/data/lcls/ds/prj/public01/xtc', detectors=['archon'])
    #ds = DataSource(exp='rix101214125', run=138, dir='/sdf/data/lcls/ds/prj/public01/xtc', detectors=['archon'])
    ds = DataSource(exp='rixx1017523', run=590, detectors=['archon'])
    orun = next(ds.runs())
    det = orun.Detector('archon')
    peds, meta = det.calibconst['pedestals']
    exp = meta.get('experiment', None)
    run = meta.get('run', None)
    print(info_ndarr(peds, f'exp={exp},run={run}'))
    print('CALIBCONST_INFO', det.raw._info_calibconst())
    # master:    rix101214125 138 (1, 4800)  -> det.raw.calib(evt) == raw
    # this PR:   rixx1017523 464 (600, 4800) -> calib mean -0.04, std 13.5


def issue_2026_11_20(args):
    """ISSUE: PR #352
             datinfo -k exp=xpp102335627,run=16 -d epixuhr1M_0 # 1-panel detector
       PROBLEM:
    """
    from psana.detector.NDArrUtils import info_ndarr

    isubtest = 0 if args.subtest is None else int(args.subtest)
    runnum = 16 if isubtest == 0 else\
             18
    ds,run,det = ds_run_det(exp='xpp102335627', run=runnum, detname='epixuhr1M_0', max_events=5)

    print('CALIBCONST_KEYS', sorted(det.raw._calibconst.keys()))
    print('CALIBCONST_INFO', det.raw._info_calibconst())

    for ievt,evt in enumerate(run.events()):
        print(info_ndarr(det.raw.raw(evt),   'ev: %03d raw' % ievt))
        print(info_ndarr(det.raw.calib(evt), '      calib'))


def issue_2026_12_14(args):
    """ISSUE: PR #368
              datinfo -k exp=rixx45619,run=122,dir=/sdf/data/lcls/ds/prj/public01/xtc/ -d epixhr
       PROBLEM:
    """
    from psana.detector.NDArrUtils import info_ndarr

    isubtest = 0 if args.subtest is None else int(args.subtest)

    ds,run,det = ds_run_det(exp='rixx45619', run=122, dir='/sdf/data/lcls/ds/prj/public01/xtc/', detname='epixhr', max_events=5)

    print('CALIBCONST_KEYS', sorted(det.raw._calibconst.keys()))
    print('CALIBCONST_INFO', det.raw._info_calibconst())

    for ievt,evt in enumerate(run.events()):
        print(info_ndarr(det.raw.raw(evt),   'ev: %03d raw' % ievt))
        print(info_ndarr(det.raw.calib(evt), '      calib'))


def issue_2026_12_17(args):
    """ISSUE: README-2026-12-17-philip-testing-private-db
              PR #420
              cdb2 add -k exp=xpp102335627,run=54 -d epixuhr1M_0 -c geometry -f rot_z_21.3mm_geometry-def-epixuhr3x2-02.data --dbsuffix philiph
              datinfo -k exp=xpp102335627,run=54 -d epixuhr1M_0
       PROBLEM:
    """
    from psana import DataSource
    isubtest = 0 if args.subtest is None else int(args.subtest)
    dbsuffix='philiph' if isubtest == 0 else ''
    detname='epixuhr1M_0'
    print(f'dbsuffix: {dbsuffix} detname: {detname}')
    ds = DataSource(exp='xpp102335627', run=54, detname=detname, max_events=5, dbsuffix=dbsuffix, skip_calib_load=['epixuhr1M_0hw', 'epix100'])
    orun = next(ds.runs())
    det = orun.Detector(detname)
    print('CALIBCONST_KEYS', sorted(det.raw._calibconst.keys()))
    print('CALIBCONST_INFO', det.raw._info_calibconst())

#===

def issue_2026_MM_DD(args):
    """ISSUE:
       PROBLEM:
       FIX:
    """
    print('template')

#===

def argument_parser():
    from argparse import ArgumentParser
    d_tname = '0'
    d_dskwargs = 'exp=rixc00121,run=140,dir=/sdf/data/lcls/drpsrcf/ffb/rix/rixc00121/xtc'  # None
    d_detname  = 'archon' # None
    d_loglevel = 'INFO' # 'DEBUG'
    d_subtest  = None
    d_events   = 5
    h_tname    = 'test name, usually numeric number 0,...,>20, default = %s' % d_tname
    h_dskwargs = '(str) dataset kwargs for DataSource(**kwargs), default = %s' % d_dskwargs
    h_detname  = 'detector name, default = %s' % d_detname
    h_subtest  = '(str) subtest name, default = %s' % d_subtest
    h_loglevel = 'logging level, one of %s, default = %s' % (', '.join(tuple(logging._nameToLevel.keys())), d_loglevel)
    h_events   = '(int) number of events, default = %d' % d_events
    parser = ArgumentParser(description='%s is a bunch of tests for annual issues' % SCRNAME,\
                            usage='for list of implemented tests run it without parameters')
    parser.add_argument('tname',            default=d_tname,    type=str, help=h_tname)
    parser.add_argument('-k', '--dskwargs', default=d_dskwargs, type=str, help=h_dskwargs)
    parser.add_argument('-d', '--detname',  default=d_detname,  type=str, help=h_detname)
    parser.add_argument('-L', '--loglevel', default=d_loglevel, type=str, help=h_loglevel)
    parser.add_argument('-s', '--subtest',  default=d_subtest,  type=str, help=h_subtest)
    parser.add_argument('-n', '--events',   default=d_events,   type=int, help=h_events)
    return parser


def selector():
    parser = argument_parser()
    args = parser.parse_args()
    STRLOGLEV = args.loglevel
    INTLOGLEV = logging._nameToLevel[STRLOGLEV]
    logging.basicConfig(format='[%(levelname).1s] %(filename)s L%(lineno)04d: %(message)s', level=INTLOGLEV)

    TNAME = args.tname # sys.argv[1] if len(sys.argv)>1 else '0'

    if   TNAME in ('0',): issue_2026_mm_dd()     # template
    elif TNAME in ('1',): issue_2026_02_04()     # jungfrau_dark_proc -k exp=mfx100848724,run=49 -d jungfrau ... does not work in the step loop
    elif TNAME in ('2',): issue_2026_02_26()     # jungfrau_dark_proc -k exp=xppc00125,run=6 -d jungfrau1M -o work1 --stepnum 0 does not work
    elif TNAME in ('3',): issue_2026_03_16()     # gabriel or phil(?) deployed pedestal constants have the wrong dtype: float64 instead of float32
    elif TNAME in ('4',): issue_2026_03_27(args) # Vincent sees unusual looking images for the jungfrau 1M in xppc00125 run 77
    elif TNAME in ('5',): issue_2026_04_01(args) # test of emulated data for epixuhr3x2
    elif TNAME in ('6',): issue_2026_04_10(args) # Philip test epixquad1kfps raw
    elif TNAME in ('7',): issue_2026_04_15(args) # various images selected by -s [#]
    elif TNAME in ('8',): issue_2026_05_01(args) # test epixquad1kfps raw
    elif TNAME in ('9',): issue_2026_05_04(args) # JWT example fro murali
    elif TNAME in ('10',):issue_2026_05_05(args) # test for datinfo
    elif TNAME in ('11',):issue_2026_06_03(args) # JWT tests (Murali)
    elif TNAME in ('12',):issue_2026_07_01(args) # Mona - epixquad1kfps ghost pixels. exp=ued1015980,run=5
    elif TNAME in ('13',):issue_2026_07_08(args) # gabriel cm correction for epix100 needs in 3d array
    elif TNAME in ('14',):issue_2026_07_25(args) # Yanwen Sun: masks for a jungfrau 1M in xppx49520 (psana1, 2022) and xpp101570426 (psana2, 2026)'?
    elif TNAME in ('15',):issue_2026_08_13()     # Print the Kerberos headers
    elif TNAME in ('16',):issue_2026_08_19()     # for Murali can't add document to psdm DB
    elif TNAME in ('17',):issue_2026_08_25(args) # kerberos access to DB (for Murali), see --subtest
    elif TNAME in ('18',):issue_2026_08_31(args) # delete documents
    elif TNAME in ('19',):issue_2026_09_08(args) # kerberos access to DB with query (for Murali), see --subtest
    elif TNAME in ('20',):issue_2026_09_09(args) # Philip timestamp is 1990...
    elif TNAME in ('21',):issue_2026_09_21(args) # Philip, calib for epixuhr3x2
    elif TNAME in ('22',):issue_2026_10_05(args) # Mona, jungfrau common mode does not work in raw.calib(evt, cversion=3, cmpars=CM)
    elif TNAME in ('23',):issue_2026_10_07(args) # config and event loop for epixm
    elif TNAME in ('24',):issue_2026_10_15(args) # Stefano - SegGeometryJungfrauV2.pix_area_arr is unusable
    elif TNAME in ('25',):issue_2026_10_18(args) # Stefano - SegGeometryEpixUHR3x2V1.make_pixel_coord_arrs(), wide-pixel-center flavour
    elif TNAME in ('26',):issue_2026_10_24(args) # Cong - after lcls2_091526 find no calibration constants for the archon in rix101214125
    elif TNAME in ('27',):issue_2026_11_04(args) # test epics2d.py for axis, alvium, etc.
    elif TNAME in ('28',):issue_2026_11_16(args) # PR #315-calib-legacy-detname-fallback
    elif TNAME in ('29',):issue_2026_11_20(args) # PR #352-cpo/AI single/double panel epixuhr3x2. -s 0/1 = run 16/18
    elif TNAME in ('30',):issue_2026_12_14(args) # PR #368
    elif TNAME in ('31',):issue_2026_12_17(args) # PR #420 - Philip - issue in test of private DB

    elif TNAME in ('99',):issue_2026_MM_DD(args) # template
    else:
        print(USAGE())
        exit('\nTEST "%s" IS NOT IMPLEMENTED'%TNAME)
    exit('END OF TEST %s'%TNAME)


def USAGE():
    import inspect
    return '\n  %s <TNAME>\n' % sys.argv[0].split('/')[-1]\
         + '\n'.join([s for s in inspect.getsource(selector).split('\n') if "TNAME in" in s])\
         + '\n\nHELP:\n  list of parameters: ./%s -h\n  list of tests:      ./%s' % (SCRNAME, SCRNAME)


if __name__ == "__main__":
    if len(sys.argv)==1:
        print(USAGE())
        exit('\nMISSING ARGUMENTS -> EXIT')
    selector()

# EOF
