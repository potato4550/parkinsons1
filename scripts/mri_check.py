#!/usr/bin/env python3
"""Is this file really an MRI?  Used by the scan server before any prediction, and runnable on its own:
    python scripts/mri_check.py some_scan.nii.gz other.jpg       (or:  --folder ../ds005892  to test every T1w scan)
3D files (.nii/.nii.gz): rule checks on dimensions, voxel size, head size, smoothness, symmetry, tissue contrast. T1 contrast is checked later, after alignment to the T1 template.
2D pictures (.jpg/.png): 11 simple image features + a small logistic-regression model (web/public/data/mri_detector.json).
Returns {is_mri, kind, t1_like, confidence, reasons}. Heuristic, not a medical tool."""
import json, sys, glob
from pathlib import Path
import numpy as np

MODEL = Path(__file__).resolve().parents[1] / 'web/public/data/mri_detector.json'

# ---------- 3D volumes ----------
def _kmeans3(x, iters=15):
    c = np.percentile(x, [15, 50, 85]).astype(float)
    for _ in range(iters):
        lab = np.argmin(np.abs(x[:, None] - c[None]), 1)
        c = np.array([x[lab == k].mean() if (lab == k).any() else c[k] for k in range(3)])
    lab = np.argmin(np.abs(x[:, None] - c[None]), 1); o = np.argsort(c)
    return c[o], np.array([(lab == k).mean() for k in o])

def check_volume(a, zooms):
    """a: 3D array in any orientation, zooms: voxel size in mm. Returns dict."""
    r = {'format': 'volume', 'is_mri': False, 'kind': 'not a brain MRI', 't1_like': None, 'confidence': 0.0, 'reasons': []}
    why, ok = r['reasons'], {}
    a = np.nan_to_num(np.asarray(a, np.float32))
    ok['3D volume'] = a.ndim == 3
    shape = np.array(a.shape); z = np.array(zooms[:3], float); ext = shape * z
    ok['plausible matrix size (64-700 voxels per side)'] = bool(shape.min() >= 64 and shape.max() <= 700)
    ok['plausible voxel size (0.3-4.5 mm)'] = bool(z.min() >= 0.3 and z.max() <= 4.5)
    ok['head-sized field of view (110-450 mm)'] = bool(ext.min() >= 110 and ext.max() <= 450)
    p995 = np.percentile(a, 99.5)
    ok['has signal variation'] = bool(p995 > 0 and np.ptp(a) > 0)
    if not ok['has signal variation']:
        r['reasons'] = ['image is empty or constant']; return r
    fg = a > 0.1 * p995; frac = fg.mean()
    ok['head-like foreground (5-85% of the volume)'] = bool(0.05 <= frac <= 0.85)
    c = tuple(slice(int(s * .25), int(s * .75)) for s in a.shape); ac = a[c]
    sm = np.corrcoef(ac[:-1].ravel(), ac[1:].ravel())[0, 1]
    ok['smooth like anatomy, not noise'] = bool(sm > 0.85)
    sym = np.corrcoef(ac.ravel(), ac[::-1].ravel())[0, 1] if True else 0  # flip along axis 0 (left-right after canonical orientation)
    ok['left-right symmetric like a head'] = bool(sym > 0.55)
    m = ac > 0.15 * p995
    ok['internal tissue contrast'] = bool(m.sum() > 1000 and ac[m].std() / max(ac[m].mean(), 1e-6) > 0.15)
    for k, v in ok.items():
        if not v: why.append('failed: ' + k)
    base = ['3D volume', 'plausible matrix size (64-700 voxels per side)', 'plausible voxel size (0.3-4.5 mm)', 'head-sized field of view (110-450 mm)',
            'has signal variation', 'head-like foreground (5-85% of the volume)', 'smooth like anatomy, not noise', 'left-right symmetric like a head', 'internal tissue contrast']
    passed = sum(ok[k] for k in base); r['confidence'] = passed / len(base)
    r['is_mri'] = passed == len(base)
    if not r['is_mri']:
        return r
    # T1 vs other contrast cannot be judged reliably from raw intensities; the server checks it after alignment
    # (correlation with the standard T1 brain, scan_group_map.LAST_QC['template_corr_smooth']).
    r['t1_like'] = None
    r['kind'] = '3D head/brain volume (MRI-like; T1 contrast is checked after alignment)'
    return r

def check_nifti(path):
    import nibabel as nib
    try:
        img = nib.load(str(path)); a = np.asanyarray(img.dataobj)
    except Exception as e:
        return {'format': 'nifti', 'is_mri': False, 'kind': 'not a readable NIfTI file', 't1_like': False, 'confidence': 0.0, 'reasons': [f'could not read as NIfTI ({type(e).__name__})']}
    if a.ndim == 4 and a.shape[3] == 1: a = a[..., 0]
    if a.ndim == 4:
        return {'format': 'nifti', 'is_mri': True, 'kind': f'MRI time series with {a.shape[3]} volumes (fMRI/diffusion), not a structural T1 scan', 't1_like': False, 'confidence': 0.6, 'reasons': ['4D file: this model needs a single 3D T1-weighted scan']}
    if a.ndim != 3:
        return {'format': 'nifti', 'is_mri': False, 'kind': 'not a 3D image', 't1_like': False, 'confidence': 0.0, 'reasons': [f'file has {a.ndim} dimensions']}
    img = nib.as_closest_canonical(img); a = np.asanyarray(img.dataobj)
    if a.ndim == 4: a = a[..., 0]
    out = check_volume(a, img.header.get_zooms()); out['format'] = 'nifti'; return out

# ---------- 2D pictures (jpg/png) ----------
FEATURES = ['saturation', 'dark_fraction', 'border_darkness', 'center_vs_border', 'lr_symmetry', 'edge_density', 'entropy', 'median_vs_p99', 'smoothness', 'high_freq', 'bright_blob_compactness']

def image_features(im):
    """im: PIL image. Returns the 11 features as a vector."""
    from PIL import Image
    im = im.convert('RGB'); im.thumbnail((256, 256)); rgb = np.asarray(im, np.float32) / 255
    sat = float((np.abs(rgb[..., 0] - rgb[..., 1]) + np.abs(rgb[..., 1] - rgb[..., 2]) + np.abs(rgb[..., 0] - rgb[..., 2])).mean() / 3)
    g = rgb.mean(2); g = (g - g.min()) / max(np.ptp(g), 1e-6); h, w = g.shape
    dark = float((g < .08).mean()); b = max(2, int(.08 * min(h, w)))
    ring = np.concatenate([g[:b].ravel(), g[-b:].ravel(), g[:, :b].ravel(), g[:, -b:].ravel()]); border = float(ring.mean())
    cen = g[h // 4:3 * h // 4, w // 4:3 * w // 4]; cvb = float(min(cen.mean() / (ring.mean() + 1e-3), 20))
    sym = float(np.corrcoef(g.ravel(), g[:, ::-1].ravel())[0, 1]) if g.std() > 0 else 0.0
    gy, gx = np.gradient(g); edge = float(np.hypot(gx, gy).mean())
    hist = np.histogram(g, 32, (0, 1))[0] / g.size; ent = float(-(hist[hist > 0] * np.log2(hist[hist > 0])).sum())
    mv = float(np.median(g) / (np.percentile(g, 99) + 1e-6))
    smooth = float(np.corrcoef(g[:, :-1].ravel(), g[:, 1:].ravel())[0, 1]) if g.std() > 0 else 0.0
    f = np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean()))); yy, xx = np.ogrid[:h, :w]; rr = np.hypot(yy - h / 2, xx - w / 2)
    hf = float(f[rr > min(h, w) / 4].sum() / (f.sum() + 1e-6))
    m = g > .3; ys, xs = np.nonzero(m)
    blob = float(m.mean() / (((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1) / (h * w)) + 1e-6)) if m.any() else 0.0
    v = np.array([sat, dark, border, cvb, sym, edge, ent, mv, smooth, hf, blob], np.float64)
    return np.nan_to_num(v)

def check_image(path):
    from PIL import Image
    out = {'format': 'image', 'is_mri': False, 'kind': 'not an MRI picture', 't1_like': False, 'confidence': 0.0, 'reasons': []}
    try: im = Image.open(path)
    except Exception as e:
        out['kind'] = 'not a readable image'; out['reasons'].append(f'could not open ({type(e).__name__})'); return out
    if not MODEL.exists():
        out['reasons'].append('mri_detector.json missing: run scripts/train_mri_detector.py'); return out
    m = json.loads(MODEL.read_text()); x = (image_features(im) - np.array(m['mean'])) / np.array(m['sd'])
    p = float(1 / (1 + np.exp(-(x @ np.array(m['coef']) + m['intercept']))))
    out['confidence'] = p; out['is_mri'] = p >= .5
    out['kind'] = 'MRI slice picture (2D)' if out['is_mri'] else 'not an MRI picture'
    top = sorted(zip(FEATURES, x * np.array(m['coef'])), key=lambda t: -abs(t[1]))[:3]
    out['reasons'] = [f"{n} pushes toward {'MRI' if c > 0 else 'not MRI'}" for n, c in top]
    if out['is_mri']: out['reasons'].append('a flat picture cannot be scored: upload the full 3D .nii/.nii.gz scan')
    return out

def check_file(path, name=None):
    n = (name or str(path)).lower()
    if n.endswith(('.nii', '.nii.gz')): return check_nifti(path)
    if n.endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')): return check_image(path)
    return {'format': 'unknown', 'is_mri': False, 'kind': 'unsupported file type', 't1_like': False, 'confidence': 0.0, 'reasons': ['use .nii or .nii.gz for the model (.jpg/.png are checked but cannot be scored)']}

if __name__ == '__main__':
    files = [f for f in sys.argv[1:] if not f.startswith('--')]
    if '--folder' in sys.argv:
        root = sys.argv[sys.argv.index('--folder') + 1]; files = sorted(glob.glob(f'{root}/**/*T1w.nii.gz', recursive=True))
        res = [check_file(f) for f in files]; ok = sum(r['is_mri'] for r in res); t1 = sum(r['t1_like'] for r in res)
        print(f'{len(res)} T1w scans: {ok} recognised as MRI, {t1} as T1-like'); [print('NOT RECOGNISED', f, r['reasons']) for f, r in zip(files, res) if not r['is_mri']]; sys.exit()
    for f in files:
        r = check_file(f); print(f"{Path(f).name}: {'MRI' if r['is_mri'] else 'NOT MRI'} | {r['kind']} | T1-like={r['t1_like']} | confidence {r['confidence']:.2f}"); [print('   -', x) for x in r['reasons']]
