#!/usr/bin/env python3
"""DICOM 4D CT -> one .ct4d file for CTBakeGS 4D.

Input: a folder with one sub-folder of DICOM slices per phase (the sub-folder names, sorted, are the phase names).
Output: zstd-compressed int16 HU volumes of all phases and, with --register, the displacement of every phase
relative to the reference phase (elastix b-spline), which the viewer needs only for the "moved" comparison.

    pip install numpy scipy pydicom zstandard itk-elastix
    python ct4d_from_dicom.py CASE_DIR -o case.ct4d --register --landmarks PTS_DIR

Everything runs on the local machine; nothing is uploaded.
"""
import argparse, glob, json, os, struct, sys, time
import numpy as np


def read_phase(folder):
    import pydicom
    sl = []
    for f in glob.glob(os.path.join(folder, '*')):
        if os.path.isdir(f): continue
        try: d = pydicom.dcmread(f)
        except Exception: continue
        if not hasattr(d, 'ImagePositionPatient') or not hasattr(d, 'PixelData'): continue
        sl.append(d)
    if not sl: raise SystemExit(f'no DICOM slices in {folder}')
    o = np.array(sl[0].ImageOrientationPatient, float); row, col = o[:3], o[3:]; nrm = np.cross(row, col)
    sl.sort(key=lambda d: float(np.dot(nrm, np.array(d.ImagePositionPatient, float))))
    pos = np.array([np.dot(nrm, np.array(d.ImagePositionPatient, float)) for d in sl]); dz = np.diff(pos)
    if len(sl) > 1 and (dz.max() - dz.min()) > 0.01 * abs(dz.mean()) + 1e-3: raise SystemExit(f'{folder}: slices are not evenly spaced ({dz.min():.3f} to {dz.max():.3f} mm)')
    v = np.stack([d.pixel_array.astype(np.float32) * float(getattr(d, 'RescaleSlope', 1)) + float(getattr(d, 'RescaleIntercept', 0)) for d in sl])
    ps = [float(x) for x in sl[0].PixelSpacing]                     # [row spacing (y), column spacing (x)]
    geo = dict(dims=[int(v.shape[2]), int(v.shape[1]), int(v.shape[0])], spacing=[ps[1], ps[0], float(dz.mean()) if len(sl) > 1 else float(sl[0].SliceThickness)],
               origin=[float(x) for x in sl[0].ImagePositionPatient], row=row.tolist(), col=col.tolist(), normal=nrm.tolist())
    return np.clip(np.round(v), -1024, 3071).astype('<i2'), geo


def read_phase_nrrd(path):
    """One phase from a NRRD file (short, gzip or raw, axis-aligned). Axes with a negative direction are flipped so that all directions are positive."""
    import gzip
    raw = open(path, 'rb').read(); cut = raw.index(b'\n\n'); hd = {}
    for ln in raw[:cut].decode('ascii', 'replace').split('\n')[1:]:
        if ln.startswith('#') or ':' not in ln: continue
        k, val = ln.split(':', 1); hd[k.strip()] = val.lstrip('=').strip()
    if hd.get('type') not in ('short', 'int16', 'signed short', 'short int'): raise SystemExit(f'{path}: type {hd.get("type")} is not supported')
    nx, ny, nz = [int(x) for x in hd['sizes'].split()]
    body = raw[cut + 2:]; enc = hd.get('encoding', 'raw')
    if enc in ('gzip', 'gz'): body = gzip.decompress(body)
    elif enc != 'raw': raise SystemExit(f'{path}: encoding {enc} is not supported')
    v = np.frombuffer(body, '<i2' if hd.get('endian', 'little') == 'little' else '>i2', nx * ny * nz).reshape(nz, ny, nx).astype('<i2')
    D = np.array([[float(x) for x in t.strip('() ').split(',')] for t in hd['space directions'].replace(') (', ')|(').split('|')])
    if np.abs(D - np.diag(np.diag(D))).max() > 1e-4 * np.abs(D).max(): raise SystemExit(f'{path}: oblique axes are not supported')
    o = np.array([float(x) for x in hd['space origin'].strip('() ').split(',')]); sp = np.abs(np.diag(D)); n = [nx, ny, nz]
    for a in range(3):
        if D[a, a] < 0: v = np.flip(v, 2 - a); o[a] += D[a, a] * (n[a] - 1)
    geo = dict(dims=[nx, ny, nz], spacing=[float(x) for x in sp], origin=[float(x) for x in o], row=[1.0, 0.0, 0.0], col=[0.0, 1.0, 0.0], normal=[0.0, 0.0, 1.0], space=hd.get('space'))
    return np.clip(np.ascontiguousarray(v), -1024, 3071).astype('<i2'), geo


def reduce_(v, f):   # mean over f[0] x f[1] x f[2] blocks (z, y, x)
    z, y, x = [n // k * k for n, k in zip(v.shape, f)]
    return v[:z, :y, :x].reshape(z // f[0], f[0], y // f[1], f[1], x // f[2], f[2]).mean((1, 3, 5))


def register(vols, ref, sp, dims, G, grid_mm, iters, log, cache=None, deadline=None):
    """Displacement u (mm, along image x, y, z) with: a point p of the reference phase is at p + u(p) in phase k. On a G-mm grid, node i at i*G mm from the first voxel centre."""
    import itk
    from scipy.ndimage import map_coordinates
    f = [1 if sp[2] >= 1.2 else 2, 1 if sp[1] >= 1.2 else 2, 1 if sp[0] >= 1.2 else 2]      # z, y, x: registration on about 1.2 to 2.4 mm voxels
    hs = [sp[0] * f[2], sp[1] * f[1], sp[2] * f[0]]
    def img(h):
        im = itk.image_from_array(np.ascontiguousarray(h, dtype='f4')); im.SetSpacing([float(s) for s in hs]); im.SetOrigin([float(sp[i] * (f[2 - i] - 1) / 2) for i in range(3)]); return im
    prep = lambda v: reduce_(np.clip(v.astype('f4'), -1000, 700), f)
    hdim = [n // k for n, k in zip(vols[ref].shape, f)]
    levels = int(max(1, min(4, np.floor(np.log2(max(min(hdim), 16) / 16)) + 1)))      # the coarsest level keeps about 16 voxels along the shortest axis
    po = itk.ParameterObject.New(); pm = po.GetDefaultParameterMap('bspline', levels, float(grid_mm))
    pm['Metric'] = ['AdvancedNormalizedCorrelation']; pm['MaximumNumberOfIterations'] = [str(iters)]; pm['NumberOfSpatialSamples'] = [str(int(min(8000, max(500, np.prod(hdim) // 4))))]
    po.AddParameterMap(pm)
    def ncc(a, b, m): a = a[m] - a[m].mean(); b = b[m] - b[m].mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
    gd = [int(np.ceil(dims[i] * sp[i] / G)) + 1 for i in range(3)]
    fixh = prep(vols[ref]); F = img(fixh); body = fixh > -900
    zz, yy, xx = np.meshgrid(*[np.arange(n, dtype='f4') for n in fixh.shape], indexing='ij')
    gz, gy, gx = np.meshgrid(*[np.arange(gd[2 - i], dtype='f4') * G for i in range(3)], indexing='ij')
    o = [sp[i] * (f[2 - i] - 1) / 2 for i in range(3)]
    hi = [(gz - o[2]) / hs[2], (gy - o[1]) / hs[1], (gx - o[0]) / hs[0]]
    out, rep = {}, {}
    for k in range(len(vols)):
        if k == ref: continue
        cf = cache and os.path.join(cache, f'dvf_{k}.npz')
        if cf and os.path.exists(cf):
            z = np.load(cf, allow_pickle=True); out[k] = z['u']; rep[k] = z['rep'].item(); continue
        if deadline and time.time() > deadline: log('time limit reached: run the same command again to continue'); sys.exit(3)
        t0 = time.time(); movh = prep(vols[k])
        _, tp = itk.elastix_registration_method(F, img(movh), parameter_object=po, log_to_console=False)
        d = itk.array_from_image(itk.transformix_deformation_field(img(movh), tp)).astype('f4')          # (z, y, x, 3) mm
        w = map_coordinates(movh, [zz + d[..., 2] / hs[2], yy + d[..., 1] / hs[1], xx + d[..., 0] / hs[0]], order=1)
        u = np.stack([map_coordinates(d[..., c], hi, order=1, mode='nearest') for c in range(3)])        # (3, gz, gy, gx) mm
        J = np.linalg.det(np.stack([np.stack(np.gradient(u[c], G, axis=(2, 1, 0)), -1) for c in range(3)], -2) + np.eye(3))
        mag = np.linalg.norm(d, axis=-1)[body]
        rep[k] = dict(nccBefore=ncc(fixh, movh, body), nccAfter=ncc(fixh, w, body), dispMeanMm=float(mag.mean()), dispP99Mm=float(np.percentile(mag, 99)), dispMaxMm=float(mag.max()), foldedFraction=float((J <= 0).mean()), seconds=time.time() - t0)
        log(f'  phase {k}: NCC {rep[k]["nccBefore"]:.4f} -> {rep[k]["nccAfter"]:.4f}, displacement mean {mag.mean():.2f} / p99 {np.percentile(mag, 99):.2f} / max {mag.max():.2f} mm, folded {100 * rep[k]["foldedFraction"]:.3f} %, {time.time() - t0:.0f} s')
        out[k] = u
        if cf: np.savez(cf + '.tmp.npz', u=u, rep=np.array(rep[k], dtype=object)); os.replace(cf + '.tmp.npz', cf)
    return out, gd, rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('case_dir'); ap.add_argument('-o', '--out', required=True)
    ap.add_argument('--name', default=None); ap.add_argument('--ref', default=None, help='reference phase (sub-folder name); default: the first')
    ap.add_argument('--phases', default=None, help='comma-separated sub-folder names to use; default: all')
    ap.add_argument('--look', default=None, help='look preset the viewer selects on opening (e.g. lung, soft, bone)')
    ap.add_argument('--cycle', type=float, default=None, help='length of the cycle in seconds')
    ap.add_argument('--not-periodic', action='store_true')
    ap.add_argument('--register', action='store_true', help='add the displacement fields (elastix); needed only for the "moved" comparison')
    ap.add_argument('--dvf-grid', type=float, default=4.0, help='spacing of the stored displacement grid, mm')
    ap.add_argument('--bspline-grid', type=float, default=12.0); ap.add_argument('--iterations', type=int, default=300)
    ap.add_argument('--landmarks', default=None, help='folder with <phase>.pts files (x y z in mm per line, patient coordinates)')
    ap.add_argument('--landmark-offset', default='0,0,0', help='mm added to the landmark coordinates before use (x,y,z)')
    ap.add_argument('--cache', default=None, help='folder for intermediate results; with it, an interrupted run continues where it stopped')
    ap.add_argument('--time-limit', type=float, default=None, help='stop cleanly (exit code 3) before starting a registration after this many seconds; needs --cache')
    ap.add_argument('--source', default=None); ap.add_argument('--zstd-level', type=int, default=10)
    a = ap.parse_args()
    import zstandard as zstd
    log = lambda s: print(s, flush=True)
    import re
    nrrds = sorted(f for f in os.listdir(a.case_dir) if f.lower().endswith('.nrrd'))
    numkey = lambda t: [float(x) if x.replace('.', '', 1).isdigit() else x for x in re.findall(r'\d+\.?\d*|\D+', t)]
    if nrrds:                                             # one NRRD file per phase (e.g. 10%.nrrd ... 100%.nrrd, CT0.nrrd ...)
        files = {re.sub(r'%?\.nrrd$', '', f, flags=re.I): f for f in nrrds}; names = sorted(files, key=numkey)
    else:
        files = None; names = sorted(d for d in os.listdir(a.case_dir) if os.path.isdir(os.path.join(a.case_dir, d)))
    if a.phases: names = [n for n in a.phases.split(',')]
    if len(names) < 2: raise SystemExit('need at least two phase folders')
    ref = names.index(a.ref) if a.ref else 0
    vols, geo = [], None
    t_start = time.time()
    if a.cache: os.makedirs(a.cache, exist_ok=True)
    for n in names:
        cv = a.cache and os.path.join(a.cache, f'ct_{n}.npy')
        if cv and os.path.exists(cv) and os.path.exists(cv + '.json'): v, g = np.load(cv, mmap_mode='r'), json.load(open(cv + '.json'))
        else:
            v, g = read_phase_nrrd(os.path.join(a.case_dir, files[n])) if files else read_phase(os.path.join(a.case_dir, n))
            if cv: np.save(cv + '.tmp.npy', v); os.replace(cv + '.tmp.npy', cv); json.dump(g, open(cv + '.json', 'w')); v = np.load(cv, mmap_mode='r')
        log(f'{n}: {g["dims"]} voxels, {g["spacing"]} mm, HU {int(v.min())} to {int(v.max())}')
        if geo is None: geo = g
        elif g['dims'] != geo['dims'] or max(abs(x - y) for x, y in zip(g['spacing'] + g['origin'], geo['spacing'] + geo['origin'])) > 1e-2: raise SystemExit(f'phase {n} is on a different grid')
        vols.append(v)
    dims, sp = geo['dims'], geo['spacing']
    head = {'format': 'ct4d', 'version': 1, 'name': a.name or os.path.basename(os.path.abspath(a.case_dir)), 'dims': dims, 'spacing': sp, 'rowDir': [1, 0, 0], 'colDir': [0, 1, 0], 'normal': [0, 0, 1],
            'patientOrigin': geo['origin'], 'patientRow': geo['row'], 'patientCol': geo['col'], 'patientNormal': geo['normal'], 'phases': names, 'ref': ref, 'codec': 'zstd'}
    if a.look: head['look'] = a.look
    if a.cycle: head['cycle'] = a.cycle
    if a.not_periodic: head['periodic'] = False
    if a.source: head['source'] = a.source
    dvf, G = {}, a.dvf_grid
    if a.register:
        log('registration (reference -> each phase)')
        try: dvf, gd, rep = register(vols, ref, sp, dims, G, a.bspline_grid, a.iterations, log, a.cache, t_start + a.time_limit if a.time_limit else None)
        except SystemExit: raise
        except Exception as e: log(f'registration failed ({e}); the file is written without displacement fields'); dvf, gd, rep = {}, None, {}
        if dvf: head['dvf'] = {'dims': gd, 'spacing': [G, G, G], 'scale': 0.01, 'note': f'elastix b-spline ({a.bspline_grid:g} mm grid, normalized correlation, up to 4 levels, {a.iterations} iterations), reference phase -> each phase; mm*100 along image x,y,z; node i at i*{G:g} mm from the first voxel centre',
                       'report': {names[k]: r for k, r in rep.items()}}
    if a.landmarks:
        from scipy.ndimage import map_coordinates
        off = np.array([float(x) for x in a.landmark_offset.split(',')]); M = np.array([geo['row'], geo['col'], geo['normal']])
        lm = {}
        for n in names:
            p = os.path.join(a.landmarks, n + '.pts')
            if os.path.exists(p): lm[n] = ((np.loadtxt(p, comments='#').reshape(-1, 3) + off - np.array(geo['origin'])) @ M.T)      # mm along image x, y, z from the first voxel centre
        if names[ref] in lm:
            r = lm[names[ref]]; tre = {}
            hu = map_coordinates(vols[ref].astype('f4'), [r[:, 2] / sp[2], r[:, 1] / sp[1], r[:, 0] / sp[0]], order=1, mode='nearest')
            log(f'landmarks: {len(r)} points, HU at the points of the reference phase: median {np.median(hu):.0f} (5-95 %: {np.percentile(hu, 5):.0f} to {np.percentile(hu, 95):.0f})')
            for k, n in enumerate(names):
                if k == ref or n not in lm or len(lm[n]) != len(r): continue
                e0 = np.linalg.norm(r - lm[n], axis=1); t = [float(e0.mean()), None]
                if k in dvf:
                    uq = np.round(dvf[k] * 100) / 100; g = r / G
                    dd = np.stack([map_coordinates(uq[c], [g[:, 2], g[:, 1], g[:, 0]], order=1, mode='nearest') for c in range(3)], 1)
                    e1 = np.linalg.norm(r + dd - lm[n], axis=1); t[1] = float(e1.mean())
                    log(f'  landmarks {n}: {e0.mean():.2f} ± {e0.std():.2f} mm without motion, {e1.mean():.2f} ± {e1.std():.2f} mm with the stored field')
                else: log(f'  landmarks {n}: {e0.mean():.2f} ± {e0.std():.2f} mm without motion')
                tre[n] = t
            head['tre'] = tre
        head['landmarks'] = {n: v.tolist() for n, v in lm.items()}
    cctx = zstd.ZstdCompressor(level=a.zstd_level, threads=-1); parts, off = [], 0; tmp = a.out + '.body'
    with open(tmp, 'wb') as tf:
        def add(name, arr):
            nonlocal off
            raw = np.ascontiguousarray(arr).tobytes(); c = cctx.compress(raw); parts.append({'name': name, 'offset': off, 'length': len(c), 'rawLength': len(raw)}); tf.write(c); off += len(c)
        for n, v in zip(names, vols): add('ct' + n, v)
        for k in sorted(dvf): add('dvf' + names[k], np.round(dvf[k] * 100).clip(-32767, 32767).astype('<i2'))
    head['parts'] = parts; hj = json.dumps(head).encode()
    with open(a.out, 'wb') as f:
        f.write(b'CT4D'); f.write(struct.pack('<I', len(hj))); f.write(hj)
        with open(tmp, 'rb') as b:
            while True:
                c = b.read(1 << 24)
                if not c: break
                f.write(c)
    os.remove(tmp); log(f'{a.out}: {os.path.getsize(a.out) / 1e6:.1f} MB, {len(names)} phases' + (', with displacement fields' if dvf else ''))


if __name__ == '__main__':
    main()
