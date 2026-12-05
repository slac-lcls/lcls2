"""Calibration constants of Jungfrau modules for the GPU DRP's Jungfrau detectors.

Each function returns (bytes, warnings): float32 bytes laid out [4][len(sernos)][512*1024],
or None on failure, and notes for the operator about a default used.  Failures are only
logged.  The first axis is indexed by a pixel's gain bits: 00, 01 and 11 select psana's
stages 0, 1 and 2, and 10 is invalid, so its plane is zeros, as psana's cversion 3 ccons.
Modules are found in the constants by segment number, as psana's calib_jungfrau() does;
constants of a single segment apply to every module, as psana's broadcasting has them."""

import logging

import numpy as np

MODULE_PIXELS = 512 * 1024
STAGE_OF_RANGE = (0, 1, None, 2)    # psana's gain stage for each gain-bit value
STATUS_BITS = (1 << 64) - 1         # pixel_status bits that mark a pixel bad, as psana's default


def _fail(msg):
    logging.error('jungfrau: %s', msg)


def _warn(warns, msg):
    logging.warning('jungfrau: %s', msg)
    warns.append(msg)


def _detector(sernos, calibdet):
    """The (short, long) name of the calibdb detector holding all the modules, or None.

    psana matches the whole detector's name, but a DRP sees only its own modules, which
    may be in several detectors, e.g. after a module was swapped: calibdet picks one."""
    from psalg.calibdb import detector_entries
    entries = [(short, long) for short, long in detector_entries('jungfrau')
               if all(serno in long.split('_')[1:] for serno in sernos)]
    if calibdet:
        entries = [entry for entry in entries if entry[0] == calibdet]
        if not entries:
            _fail(f'calibDet {calibdet} does not hold modules {sernos}')
            return None
    exact = [entry for entry in entries if entry[1] == '_'.join(['jungfrau'] + sernos)]
    if len(exact) == 1:
        return exact[0]
    if not entries:
        _fail(f'modules {sernos} are in no calibdb detector')
        return None
    if len(entries) > 1:
        _fail(f'modules {sernos} are in calibdb detectors {[entry[0] for entry in entries]}: '
              'choose one with the calibDet kwarg')
        return None
    return entries[0]


def _fetch(sernos, exp, run, calibdet, ctypes):
    """{ctype: (ndarray, doc)} of the detector holding the modules, or None."""
    from psalg.calibdb import calib_constants
    try:
        det = _detector(sernos, calibdet)
        if det is None:
            return None
        logging.info('jungfrau: modules %s are in %s', sernos, det[0])
        return calib_constants(det[1], exp or None, run, ctypes)
    except Exception as exc:
        _fail(f'fetching {"/".join(ctypes)} from calibdb failed: {exc}')
        return None


def _segments(nda, segnos):
    return [0] * len(segnos) if nda.shape[1] == 1 else segnos


def _modules(ctype, cons, segnos):
    """The constant's [3][len(segnos)][MODULE_PIXELS] slice for the modules, or None."""
    nda, doc = cons[ctype]
    if nda.ndim != 4 or nda.shape[0] < 3 or nda.shape[-1] * nda.shape[-2] != MODULE_PIXELS \
       or max(_segments(nda, segnos)) >= nda.shape[1]:
        _fail(f'{ctype} of shape {nda.shape} is not [3][segments][512][1024] '
              f'with segments {segnos}')
        return None
    logging.info('jungfrau: %s from %s run %s, %s, segments %s', ctype, doc.get('experiment'),
                 doc.get('run'), doc.get('_id'), segnos)
    return np.asarray(nda[:3, _segments(nda, segnos)], dtype=np.float32).reshape(3, len(segnos), MODULE_PIXELS)


def _by_range(stages):
    """stages [3][...] spread over the 4 gain-bit values, with zeros for the invalid one."""
    out = np.zeros((len(STAGE_OF_RANGE),) + stages.shape[1:], dtype=np.float32)
    for rng, stage in enumerate(STAGE_OF_RANGE):
        if stage is not None:
            out[rng] = stages[stage]
    return np.ascontiguousarray(out).tobytes()


def jungfrau_pedestals(sernos, segnos, exp, run, calibdet):
    """Pedestals plus pixel_offset, which defaults to zero as in psana."""
    warns = []
    cons = _fetch(sernos, exp, run, calibdet, ('pedestals', 'pixel_offset'))
    if cons is None:
        return None, warns
    if 'pedestals' not in cons:
        _fail(f'no pedestals in calibdb for {exp} run {run}')
        return None, warns
    peds = _modules('pedestals', cons, segnos)
    if peds is None:
        return None, warns
    if 'pixel_offset' in cons:
        offs = _modules('pixel_offset', cons, segnos)
        if offs is None:
            return None, warns
        peds += offs
    else:
        logging.info('jungfrau: no pixel_offset in calibdb for %s run %s: using zeros', exp, run)
    return _by_range(peds), warns


def jungfrau_gain_factors(sernos, segnos, exp, run, calibdet):
    """psana's calib factor 1/pixel_gain, which defaults to 1, and 0 for pixels whose
    pixel_status or status_extra is bad in any stage, as psana's default mask does."""
    warns = []
    cons = _fetch(sernos, exp, run, calibdet, ('pixel_gain', 'pixel_status', 'status_extra'))
    if cons is None:
        return None, warns
    shape = (3, len(segnos), MODULE_PIXELS)
    if 'pixel_gain' in cons:
        gain = _modules('pixel_gain', cons, segnos)
        if gain is None:
            return None, warns
        fac = np.divide(1, gain, out=np.zeros_like(gain), where=gain != 0)
    else:
        _warn(warns, f'no pixel_gain in calibdb for {exp} run {run}: using gain 1')
        fac = np.ones(shape, dtype=np.float32)

    if 'pixel_status' not in cons and 'status_extra' not in cons:
        _warn(warns, f'no pixel_status in calibdb for {exp} run {run}: no pixels masked')
    for ctype in ('pixel_status', 'status_extra'):
        if ctype not in cons:
            continue
        nda, doc = cons[ctype]
        if nda.ndim == 3:               # Not per stage
            nda = nda[None]
        if nda.ndim != 4 or nda.shape[-1] * nda.shape[-2] != MODULE_PIXELS \
           or max(_segments(nda, segnos)) >= nda.shape[1]:
            _fail(f'{ctype} of shape {nda.shape} is not [stages][segments][512][1024] '
                  f'with segments {segnos}')
            return None, warns
        logging.info('jungfrau: %s from %s run %s, %s, segments %s', ctype, doc.get('experiment'),
                     doc.get('run'), doc.get('_id'), segnos)
        status = np.asarray(nda[:3, _segments(nda, segnos)]).astype(np.uint64).reshape(-1, len(segnos), MODULE_PIXELS)
        bad = np.bitwise_or.reduce(status, axis=0) & np.uint64(STATUS_BITS) != 0
        fac[:, bad] = 0
        logging.info('jungfrau: %d pixels masked by %s', int(bad.sum()), ctype)
    return _by_range(fac), warns
