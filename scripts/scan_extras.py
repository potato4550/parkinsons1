"""Adds three things to the server's /analyze result (key 'extras'): a calibrated percentage with a likely range,
an 'unusual scan' check, and the regions that pushed the score up or down. Reads scan_classifier.json and
scan_classifier_extra.json; if either is missing nothing is added. Hooked in with install(globals()) at the end of server/app.py."""
import json
from pathlib import Path
import numpy as np

def _sig(x): return 1 / (1 + np.exp(-x))

def build(res, data_dir):
    clf_p, ex_p = Path(data_dir) / 'scan_classifier.json', Path(data_dir) / 'scan_classifier_extra.json'
    if not (clf_p.exists() and ex_p.exists()): return None
    m, ex = json.loads(clf_p.read_text()), json.loads(ex_p.read_text())
    reg = res['regions']; ids = [r['region_id'] for r in reg]; z = np.array([r['z'] for r in reg], float)
    if len(z) != len(m['coef']): return None
    coef = np.array(m['coef']); x = (z - np.array(m['mean'])) / np.array(m['sd']); contrib = coef * x
    logit = float(contrib.sum() + m['intercept']); a, b = ex['platt']['a'], ex['platt']['b']
    cal = lambda l: _sig(a * l + b)
    p = float(cal(logit))
    bl = np.array(ex['boot']['w']) @ z + np.array(ex['boot']['b']); bp = cal(bl)
    lo, hi = float(min(np.percentile(bp, 10), p)), float(max(np.percentile(bp, 90), p))
    mz = float(np.abs(z).mean()); ood = ex['ood']; unusual = mz > ood['limit']
    order = np.argsort(contrib)
    top = lambda ix: [{'region_id': ids[i], 'contribution': float(contrib[i])} for i in ix]
    status, msg = ('ok', '')
    if unusual: status, msg = 'unusual', f"This scan is unusual compared with the training scans (average region deviation {mz:.2f} against a normal limit of {ood['limit']:.2f}), so the percentage should not be trusted."
    elif hi - lo > 0.5: status, msg = 'uncertain', 'The likely range is very wide, so treat this as a weak signal.'
    return {'percent': round(100 * p), 'range_low': round(100 * lo), 'range_high': round(100 * hi), 'range_note': '80% range from re-training on resampled training people; it does not include scan-processing error',
            'status': status, 'status_message': msg, 'mean_abs_z': mz,
            'pushes_patient_like': top([i for i in order[::-1][:5] if contrib[i] > 0]), 'pushes_normal_like': top([i for i in order[:5] if contrib[i] < 0]),
            'model_cv_auc': m['cv_auc'], 'best_model_in_comparison': ex['best_model'], 'calibration_brier': ex['cv_brier_calibrated']}

def _corr_parts(zneg, pat):
    """Per-region contributions to the Pearson correlation between -z and a pattern (they sum to the correlation)."""
    a, b = zneg - zneg.mean(), pat - pat.mean(); d = np.sqrt((a * a).sum() * (b * b).sum())
    return (a * b / d) if d > 1e-9 else np.zeros_like(a)

def why(res, data_dir):
    """Why this scan looks more like one disease than the other (Parkinson vs Alzheimer, textbook patterns)."""
    p = Path(data_dir) / 'typical_patterns.json'
    if not p.exists(): return None
    pats = json.loads(p.read_text())['patterns']; reg = res['regions']; ids = [r['region_id'] for r in reg]; z = np.array([r['z'] for r in reg], float)
    pat = {k: np.array([pats[k].get(str(i), 0.0) for i in ids]) for k in ('parkinson', 'alzheimer')}
    part = {k: _corr_parts(-z, v) for k, v in pat.items()}; sim = {k: float(v.sum()) for k, v in part.items()}
    margin = sim['parkinson'] - sim['alzheimer']; delta = part['parkinson'] - part['alzheimer']; order = np.argsort(delta)
    core = {k: [i for i in range(len(ids)) if pat[k][i] >= 0.6] for k in pat}
    core_z = {k: (float(z[ix].mean()) if ix else None) for k, ix in core.items()}
    top = lambda ix: [{'region_id': ids[i], 'delta': float(delta[i])} for i in ix]
    best = max(sim, key=sim.get)
    leading = 'unclear' if abs(margin) < 0.05 or sim[best] < 0.15 else best
    return {'leading': leading, 'similarity': sim, 'margin': float(margin), 'core_region_z': core_z,
            'favours_parkinson': top([i for i in order[::-1][:4] if delta[i] > 0]), 'favours_alzheimer': top([i for i in order[:4] if delta[i] < 0]),
            'note': 'Based on hand-made textbook patterns (Braak staging), not on patient scans. It explains the score; it does not prove the disease.'}

def install(g):
    """Wrap run() in server/app.py so every analysis gets res['extras']."""
    orig = g['run']
    def run(path, age=None, sex=None):
        res = orig(path, age, sex)
        try: res['extras'] = build(res, g['DATA'])
        except Exception: res['extras'] = None
        try: res['why'] = why(res, g['DATA'])
        except Exception: res['why'] = None
        return res
    g['run'] = run
