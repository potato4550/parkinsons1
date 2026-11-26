#!/usr/bin/env python3
"""Train the picture recognizer (MRI slice picture vs anything else) used by scripts/mri_check.py.
    python scripts/train_mri_detector.py --mri ../ds005892 [--mri more.nii.gz ...] [--neg some_folder_of_non_mri_images]
Positives: slices of the given NIfTI scans (axial/coronal/sagittal, many positions, random rotation/scale/brightness/JPEG).
Negatives: the sample photos/microscopy/text images bundled with scikit-image (+ any folder you pass with --neg: add X-rays, CT, photos...)
plus synthetic 'MRI-shaped' decoys (bright blob on black). Model: logistic regression on 11 hand-made image features.
Evaluation is leave-one-SOURCE-out (a whole scan or a whole negative image is held out), never random slices of the same scan.
Writes web/public/data/mri_detector.json."""
import argparse, glob, io, json, sys, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, str(Path(__file__).resolve().parent)); import mri_check as mc
from PIL import Image, ImageDraw
from sklearn.linear_model import LogisticRegression
ap = argparse.ArgumentParser(); ap.add_argument('--mri', action='append', default=[]); ap.add_argument('--neg', action='append', default=[]); ap.add_argument('--max-scans', type=int, default=40); a = ap.parse_args()
rng = np.random.default_rng(0)

def jitter(im, mri):
    im = im.rotate(rng.uniform(-12, 12), resample=Image.BILINEAR, fillcolor=(0, 0, 0) if mri else None) if rng.random() < .7 else im
    w, h = im.size; s = rng.uniform(.8, 1.2); im = im.resize((max(32, int(w * s)), max(32, int(h * s))))
    arr = np.asarray(im.convert('RGB'), np.float32); arr = np.clip((arr - arr.mean()) * rng.uniform(.7, 1.3) + arr.mean() + rng.uniform(-20, 20), 0, 255).astype(np.uint8)
    im = Image.fromarray(arr); buf = io.BytesIO(); im.save(buf, 'JPEG', quality=int(rng.integers(55, 96))); return Image.open(io.BytesIO(buf.getvalue()))

def mri_slices(path, n=24):
    import nibabel as nib
    img = nib.as_closest_canonical(nib.load(path)); v = np.nan_to_num(np.asarray(img.dataobj, np.float32))
    if v.ndim == 4: v = v[..., 0]
    lo, hi = np.percentile(v, [1, 99.5]); v = np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1); out = []
    for _ in range(n):
        ax = int(rng.integers(0, 3)); i = int(v.shape[ax] * rng.uniform(.3, .7)); sl = np.take(v, i, axis=ax)
        out.append(Image.fromarray((np.rot90(sl) * 255).astype(np.uint8)).convert('RGB'))
    return out

def decoys(n=60):
    out = []
    for _ in range(n):  # bright round blob on black, 'MRI-shaped' but not an MRI
        im = Image.new('RGB', (256, 256), (0, 0, 0)); d = ImageDraw.Draw(im); c = int(rng.integers(120, 220)); x0, y0 = rng.integers(30, 70, 2); x1, y1 = rng.integers(190, 230, 2)
        d.ellipse([x0, y0, x1, y1], fill=(c, c, c)) if rng.random() < .5 else d.rectangle([x0, y0, x1, y1], fill=(c, c, int(c * rng.uniform(.5, 1))))
        out.append(im)
    return out

def neg_sources():
    import skimage.data as sd
    src = {}
    for n in ['astronaut', 'camera', 'coins', 'moon', 'page', 'text', 'rocket', 'chelsea', 'coffee', 'horse', 'brick', 'grass', 'gravel', 'retina', 'immunohistochemistry', 'hubble_deep_field', 'colorwheel', 'clock']:
        try: src[n] = Image.fromarray(np.asarray(getattr(sd, n)())).convert('RGB')
        except Exception: pass
    for folder in a.neg:
        for f in sorted(glob.glob(f'{folder}/**/*.*', recursive=True)):
            try: src[Path(f).name] = Image.open(f).convert('RGB')
            except Exception: pass
    return src

def crops(im, n=14):
    out = []
    for _ in range(n):
        w, h = im.size; s = rng.uniform(.45, 1.0); cw, ch = int(w * s), int(h * s); x, y = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
        c = im.crop((x, y, x + cw, y + ch)); c = c.convert('L').convert('RGB') if rng.random() < .35 else c; out.append(c)
    return out

paths = []
for m in a.mri: paths += sorted(glob.glob(f'{m}/**/*T1w.nii.gz', recursive=True)) if Path(m).is_dir() else [m]
paths = paths[:a.max_scans]
if not paths: sys.exit('Give at least one MRI scan with --mri')
X, y, grp = [], [], []
for p in paths:
    for im in mri_slices(p): X.append(mc.image_features(jitter(im, True))); y.append(1); grp.append('mri:' + Path(p).name)
negs = neg_sources(); negs.update({f'decoy{i}': d for i, d in enumerate(decoys())}) if False else None
for k, im in neg_sources().items():
    for c in crops(im): X.append(mc.image_features(jitter(c, False))); y.append(0); grp.append('neg:' + k)
for i, d in enumerate(decoys()): X.append(mc.image_features(jitter(d, False))); y.append(0); grp.append(f'neg:decoy{i // 10}')
X, y, grp = np.array(X), np.array(y), np.array(grp); mu, sd = X.mean(0), np.maximum(X.std(0), 1e-6); Z = (X - mu) / sd
mk = lambda: LogisticRegression(C=1.0, max_iter=2000, class_weight='balanced')
print(f'{len(paths)} scans, {len(set(g for g in grp if g.startswith("neg:")))} non-MRI sources, {len(y)} training pictures')
# leave-one-source-out
acc = {}
for g in sorted(set(grp)):
    te = grp == g; m = mk().fit((Z[~te]), y[~te]); acc[g] = float((m.predict(Z[te]) == y[te]).mean())
pos = [v for k, v in acc.items() if k.startswith('mri:')]; neg = [v for k, v in acc.items() if k.startswith('neg:')]
print(f'held-out MRI scans correctly called MRI: {np.mean(pos):.2f} (n={len(pos)})   held-out non-MRI sources correctly rejected: {np.mean(neg):.2f} (n={len(neg)})')
print('hardest non-MRI sources:', sorted(((round(v, 2), k[4:]) for k, v in acc.items() if k.startswith('neg:')))[:4])
m = mk().fit(Z, y)
out = Path(__file__).resolve().parents[1] / 'web/public/data/mri_detector.json'
out.write_text(json.dumps({'features': mc.FEATURES, 'mean': mu.tolist(), 'sd': sd.tolist(), 'coef': m.coef_[0].tolist(), 'intercept': float(m.intercept_[0]),
                           'n_scans': len(paths), 'loso_mri_recall': float(np.mean(pos)), 'loso_nonmri_rejection': float(np.mean(neg))})); print('wrote', out)
