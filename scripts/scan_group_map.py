#!/usr/bin/env python3
"""Rough regional grey-matter comparison of T1 MRI scans: controls vs patients -> web layer JSON.

Pipeline per scan (default "refined"): affine registration to MNI152 -> template-guided brain mask -> N4 bias correction -> atlas-guided 3-class tissue split (soft grey matter); "legacy" = crude Otsu mask + k-means. Then affine registration to the MNI152
template -> AAL3 atlas moved into the scan -> grey-matter volume per AAL3 region, divided by total brain volume.
Across people: for every region, grey-matter fraction ~ group + age + sex (ordinary least squares), BH-FDR.

This is a RESEARCH-GRADE APPROXIMATION, not FreeSurfer or FastSurfer: affine-only registration, intensity-based
tissue split, crude skull stripping. Use it to look at group differences in YOUR scans, never to diagnose a person.

Usage:
  python scripts/scan_group_map.py --bids DATASET_DIR --out web/public/data/scan_group_effects.json \
      --control Control --patient PD-NC,PD-MCI [--workers 4]
Needs: pip install SimpleITK nibabel numpy scipy scikit-learn nilearn pandas
DATASET_DIR is a BIDS folder: participants.tsv (participant_id, group, age, sex) and sub-*/anat/*T1w.nii.gz.
"""
import argparse, datetime, glob, json, os, sys
import numpy as np, pandas as pd, nibabel as nib, SimpleITK as sitk
from scipy import stats
from sklearn.cluster import KMeans

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ATLAS = os.path.join(ROOT, "data/atlases/aal_3v2/AAL3/AAL3v1.nii.gz")
REGIONS = os.path.join(ROOT, "data/processed/region_metadata.csv")

def template_image():
    from nilearn import datasets
    t = datasets.load_mni152_template(resolution=2)
    return sitk_from_nib(t)

def sitk_from_nib(img):
    import tempfile
    with tempfile.TemporaryDirectory() as td:  # works on Windows, macOS and Linux
        tmp = os.path.join(td, "img.nii.gz")
        nib.save(img, tmp); return sitk.ReadImage(tmp, sitk.sitkFloat32)

def crude_brain_mask(img):
    """Threshold + largest component + hole fill. Rough: images that are already skull-stripped work best."""
    sm = sitk.SmoothingRecursiveGaussian(img, 1.5)
    thr = sitk.OtsuThreshold(sm, 0, 1)
    thr = sitk.BinaryMorphologicalOpening(thr, [3, 3, 3])
    cc = sitk.RelabelComponent(sitk.ConnectedComponent(thr))
    m = cc == 1
    m = sitk.BinaryFillhole(m)
    return sitk.Cast(m, sitk.sitkUInt8)

_PRIORS = {}

def template_priors():
    """Brain / grey / white-matter masks bundled with nilearn (MNI152), smoothed into soft priors (cached)."""
    if not _PRIORS:
        from nilearn import datasets
        t = template_image(); out = {}
        for name, fn in (("brain", datasets.load_mni152_brain_mask), ("gm", datasets.load_mni152_gm_mask), ("wm", datasets.load_mni152_wm_mask)):
            im = sitk_from_nib(fn(resolution=2))
            out[name] = sitk.SmoothingRecursiveGaussian(sitk.Cast(im > 0.5, sitk.sitkFloat32), 1.5) if name != "brain" else sitk.Cast(im > 0.5, sitk.sitkFloat32)
        _PRIORS.update(out)
    return _PRIORS

def refine_segmentation(rs, inv, pri, iters=20):
    """Template-guided brain mask, N4 bias-field correction and atlas-guided 3-class (CSF/GM/WM) EM segmentation.
    Returns (brain mask as bool array, soft grey-matter probability array) in the scan's 2 mm space."""
    warp = lambda im, interp=sitk.sitkLinear: sitk.GetArrayFromImage(sitk.Resample(im, rs, inv, interp, 0.0))
    tb, pg, pw = warp(pri["brain"]) > 0.5, warp(pri["gm"]), warp(pri["wm"])
    arr = sitk.GetArrayFromImage(rs)
    sm = sitk.SmoothingRecursiveGaussian(rs, 1.5); fg = sitk.GetArrayFromImage(sitk.OtsuThreshold(sm, 0, 1)).astype(bool)
    brain = sitk.GetImageFromArray(tb.astype(np.uint8)); brain.CopyInformation(rs)
    brain = sitk.BinaryDilate(brain, [1, 1, 1])  # allow ~2 mm of alignment error
    m = sitk.GetArrayFromImage(brain).astype(bool) & fg
    mi = sitk.GetImageFromArray(m.astype(np.uint8)); mi.CopyInformation(rs)
    mi = sitk.BinaryFillhole(sitk.RelabelComponent(sitk.ConnectedComponent(sitk.BinaryMorphologicalOpening(mi, [1, 1, 1]))) == 1)
    m = sitk.GetArrayFromImage(mi).astype(bool)
    if m.sum() < 20000: raise RuntimeError("refined brain mask too small; scan may not be a T1 head image")
    try:  # N4 bias-field correction (fixes slow brightness drift that breaks intensity-only splits)
        small = [2] * 3
        corr = sitk.N4BiasFieldCorrectionImageFilter(); corr.SetMaximumNumberOfIterations([30, 20, 10])
        lg = sitk.Cast(rs, sitk.sitkFloat32); sh = sitk.Shrink(lg, small); ms = sitk.Shrink(mi, small)
        corr.Execute(sh, ms)
        logb = corr.GetLogBiasFieldAsImage(lg); x = arr / np.maximum(np.exp(sitk.GetArrayFromImage(logb)), 1e-3)
    except Exception:
        x = arr
    pc = np.clip(1.0 - np.clip(pg + pw, 0, 1), 0.05, 1.0)
    P = np.stack([pc, np.maximum(pg, 0.05), np.maximum(pw, 0.05)], -1); P /= P.sum(-1, keepdims=True)
    v = x[m]; Pm = P[m]
    mu = (Pm * v[:, None]).sum(0) / Pm.sum(0); sd = np.full(3, v.std() / 3 + 1e-6)
    for _ in range(iters):  # EM: prior (atlas) x intensity likelihood
        L = Pm * np.exp(-0.5 * ((v[:, None] - mu) / sd) ** 2) / sd + 1e-12
        R = L / L.sum(1, keepdims=True); w = R.sum(0)
        mu = (R * v[:, None]).sum(0) / w; sd = np.sqrt((R * (v[:, None] - mu) ** 2).sum(0) / w) + 1e-6
    gmp = np.zeros(arr.shape, np.float32); gmp[m] = R[:, 1]
    LAST_QC['tissue_means'] = [float(q) for q in mu]
    return m, gmp

LAST_QC = {}  # quality numbers from the most recent process() call (read by the server)

def reference_method():
    """Method the saved scan_reference.json was built with ('legacy' if it predates the refined pipeline), so an uploaded
    scan is always measured the same way as the reference people."""
    try: return json.load(open(os.path.join(ROOT, "web/public/data/scan_reference.json"))).get("method", "legacy")
    except Exception: return "legacy"

def process(path, template, atlas_sitk, method=None):
    """method="refined": template-guided brain mask + N4 bias correction + atlas-guided soft tissue segmentation.
    method="legacy": the original crude Otsu mask and brightness-only k-means (kept for comparison). None = same method as the saved reference."""
    method = method or reference_method()
    img = sitk.ReadImage(path, sitk.sitkFloat32)
    # work at 2 mm isotropic
    size = [int(round(sz * sp / 2.0)) for sz, sp in zip(img.GetSize(), img.GetSpacing())]
    rs = sitk.Resample(img, size, sitk.Transform(), sitk.sitkLinear, img.GetOrigin(), (2, 2, 2), img.GetDirection(), 0.0)
    mask = crude_brain_mask(rs)
    arr = sitk.GetArrayFromImage(rs); m = sitk.GetArrayFromImage(mask).astype(bool)
    vals = arr[m]
    if vals.size < 20000: raise RuntimeError("brain mask too small; scan may not be a T1 head image")
    # 3-class tissue split (CSF < GM < WM in T1)
    km = KMeans(3, n_init=3, random_state=0).fit(vals.reshape(-1, 1))
    order = np.argsort(km.cluster_centers_.ravel()); gm_label = order[1]
    lab = np.zeros(arr.shape, np.uint8); lab[m] = km.predict(vals.reshape(-1, 1)) == gm_label
    brain = sitk.Mask(rs, mask)
    # affine registration brain -> template (mutual information)
    init = sitk.CenteredTransformInitializer(template, brain, sitk.AffineTransform(3), sitk.CenteredTransformInitializerFilter.MOMENTS)
    R = sitk.ImageRegistrationMethod(); R.SetMetricAsMattesMutualInformation(32); R.SetMetricSamplingStrategy(R.RANDOM); R.SetMetricSamplingPercentage(0.2, 1)
    R.SetInterpolator(sitk.sitkLinear); R.SetOptimizerAsGradientDescent(1.0, 150, convergenceMinimumValue=1e-6, convergenceWindowSize=10)
    R.SetOptimizerScalesFromPhysicalShift(); R.SetShrinkFactorsPerLevel([4, 2, 1]); R.SetSmoothingSigmasPerLevel([2, 1, 0]); R.SetInitialTransform(init, inPlace=False)
    tx = R.Execute(template, brain)
    # contrast check: after alignment, a T1 scan correlates positively with the T1 template; T2/FLAIR/other contrasts do not
    moved = sitk.GetArrayFromImage(sitk.Resample(brain, template, tx, sitk.sitkLinear, 0.0)); tarr = sitk.GetArrayFromImage(template)
    both = (moved > 0) & (tarr > 0.1 * tarr.max())
    LAST_QC['template_corr'] = float(np.corrcoef(moved[both], tarr[both])[0, 1]) if both.sum() > 5000 else float('nan')
    from scipy.ndimage import gaussian_filter  # smoothing makes the check robust to small alignment errors
    ms, ts = gaussian_filter(moved, 2), gaussian_filter(tarr, 2)
    LAST_QC['template_corr_smooth'] = float(np.corrcoef(ms[both], ts[both])[0, 1]) if both.sum() > 5000 else float('nan')
    # atlas -> scan space (inverse of template->scan mapping)
    inv = tx.GetInverse()
    atl = sitk.Resample(atlas_sitk, rs, inv, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt16)
    a = sitk.GetArrayFromImage(atl)
    LAST_QC['method'] = method
    if method == "refined":
        m, gmp = refine_segmentation(rs, inv, template_priors())
        LAST_QC['brain_volume_ml'] = float(m.sum() * 8.0 / 1000)
        gm_vox = np.bincount(a[m & (a > 0)], weights=gmp[m & (a > 0)], minlength=167)[1:167].astype(float)
        reg_vox = np.bincount(a[m & (a > 0)], minlength=167)[1:167].astype(float)
        brain_vox = float(m.sum())
        return gm_vox / brain_vox, reg_vox / brain_vox, brain_vox * 8.0
    g = lab.astype(bool)
    gm_vox = np.bincount(a[g & (a > 0)], minlength=167)[1:167].astype(float)
    reg_vox = np.bincount(a[a > 0], minlength=167)[1:167].astype(float)
    brain_vox = float(m.sum())
    LAST_QC['brain_volume_ml'] = float(brain_vox * 8.0 / 1000)
    return gm_vox / brain_vox, reg_vox / brain_vox, brain_vox * 8.0

def bh(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p); r = p[o] * n / (np.arange(n) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]; out = np.empty(n); out[o] = np.minimum(r, 1); return out

def group_stats(Y, group, covars):
    """Y: subjects x regions grey-matter fraction. group: 0/1. covars: subjects x k."""
    X = np.column_stack([np.ones(len(group)), group, covars]); n, k = X.shape
    XtXi = np.linalg.pinv(X.T @ X); B = XtXi @ X.T @ Y; res = Y - X @ B
    s2 = (res ** 2).sum(0) / (n - k); se = np.sqrt(s2 * XtXi[1, 1])
    t = B[1] / np.where(se == 0, np.nan, se); p = 2 * stats.t.sf(np.abs(t), n - k)
    n1, n0 = int(group.sum()), int((1 - group).sum())
    d = t * np.sqrt(1 / n1 + 1 / n0)  # approximate adjusted Cohen's d
    return B[1], t, p, d

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bids", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--control", default="Control"); ap.add_argument("--patient", default="PD")
    ap.add_argument("--no-adjust-global", action="store_true", help="do not adjust for total grey-matter fraction"); ap.add_argument("--glob", default="sub-*/anat/*T1w.nii.gz"); ap.add_argument("--group-col", default="group", help="participants.tsv column holding the diagnosis (e.g. diagnosis)"); ap.add_argument("--age-col", default="age"); ap.add_argument("--sex-col", default="sex", help="e.g. gender (values starting with M count as male)"); ap.add_argument("--max-per-group", type=int, default=0)
    ap.add_argument("--method", default="refined", choices=["refined", "legacy"], help="refined = template-guided mask + N4 + atlas-guided tissue split")
    a = ap.parse_args()
    part = pd.read_csv(os.path.join(a.bids, "participants.tsv"), sep="\t")
    part = part.rename(columns={a.group_col: "group", a.age_col: "age", a.sex_col: "sex"})
    ctrl = set(a.control.split(",")); pat = set(a.patient.split(","))
    template = template_image(); atlas = sitk_from_nib(nib.load(ATLAS))
    rows = []
    for _, r in part.iterrows():
        g = 0 if r["group"] in ctrl else (1 if r["group"] in pat else None)
        if g is None: continue
        files = sorted(glob.glob(os.path.join(a.bids, r["participant_id"], a.glob.split("/", 1)[1])))
        if not files: print("no scan for", r["participant_id"], file=sys.stderr); continue
        rows.append((r, g, files[0]))
    if a.max_per_group:
        keep = []; cnt = {0: 0, 1: 0}
        for r, g, f in rows:
            if cnt[g] < a.max_per_group: keep.append((r, g, f)); cnt[g] += 1
        rows = keep
    Y, G, AGE, SEX, TIV, used = [], [], [], [], [], []
    for i, (r, g, f) in enumerate(rows):
        try:
            frac, regfrac, tiv = process(f, template, atlas, a.method)
        except Exception as e:
            print(f"skip {r['participant_id']}: {e}", file=sys.stderr); continue
        Y.append(frac); G.append(g); AGE.append(float(r.get("age", np.nan))); SEX.append(1.0 if str(r.get("sex", "")).upper().startswith("M") else 0.0)
        TIV.append(tiv); used.append(r["participant_id"]); print(f"[{i+1}/{len(rows)}] {r['participant_id']} ok", flush=True)
    Y = np.array(Y); G = np.array(G); AGE = np.array(AGE); SEX = np.array(SEX)
    if G.sum() < 5 or (1 - G).sum() < 5: sys.exit("Need at least 5 scans in each group.")
    cov = np.column_stack([(AGE - np.nanmean(AGE)) / (np.nanstd(AGE) or 1), SEX]) if not np.isnan(AGE).any() else SEX.reshape(-1, 1)
    np.savez(a.out.replace('.json', '_matrix.npz'), Y=Y, group=G, age=AGE, sex=SEX, ids=np.array(used), method=a.method)
    if not a.no_adjust_global: cov = np.column_stack([cov, Y.sum(1) - Y.sum(1).mean()])
    beta, t, p, d = group_stats(Y, G, cov)
    p = np.nan_to_num(p, nan=1.0); fdr = bh(p)
    meta = pd.read_csv(REGIONS).set_index("region_id")
    regs = []
    for j, rid in enumerate(range(1, 167)):
        c = Y[G == 0, j]; q = Y[G == 1, j]; mc = float(np.mean(c)) if len(c) else 0.0
        regs.append({"region_id": rid, "region_name": str(meta.loc[rid, "region_name"]) if rid in meta.index else str(rid),
                     "mean_control": mc, "mean_patient": float(np.mean(q)), "percent_difference": float(100 * (np.mean(q) - mc) / mc) if mc > 0 else 0.0,
                     "effect_d": float(d[j]) if np.isfinite(d[j]) else 0.0, "p": float(p[j]), "fdr_p": float(fdr[j])})
    out = {"schema_version": "1", "generated_on": datetime.date.today().isoformat(), "kind": "scan_group_effects",
           "n_control": int((1 - G).sum()), "n_patient": int(G.sum()), "covariates": ["age", "sex"] if not np.isnan(AGE).any() else ["sex"],
           "quality": "approximate", "method": ("template-guided brain mask, N4 bias correction, atlas-guided soft tissue split" if a.method == "refined" else "crude Otsu mask, k-means tissue split") + ", affine registration, AAL3 grey-matter fraction; OLS group effect; BH-FDR",
           "caveat": "Group difference in these scans only. Not a diagnosis. Scanner, age and sex differences can look like disease effects.",
           "n_regions_fdr_below_0_05": int((fdr < 0.05).sum()), "regions": regs}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(out, open(a.out, "w"), indent=1)
    print(f"wrote {a.out}: {out['n_control']} controls, {out['n_patient']} patients, {out['n_regions_fdr_below_0_05']} regions with FDR<0.05")
if __name__ == "__main__": main()
