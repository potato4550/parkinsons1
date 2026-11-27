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
    cl = res.get('classifier') or {}
    validated = bool(cl['validated']) if 'validated' in cl else bool(m.get('validated', False))
    failed = cl.get('failed_checks') or m.get('failed_checks') or ([] if validated else ['validation record missing; rerun scripts/train_scan_classifier.py'])
    status, msg = ('ok', '')
    if unusual: status, msg = 'unusual', f"This scan is unusual compared with the training scans (average region deviation {mz:.2f} against a normal limit of {ood['limit']:.2f}), so the percentage should not be trusted."
    elif not validated: status, msg = 'not_validated', 'Exploratory only: the model did not pass its validation checks (' + '; '.join(failed) + '). Do not treat this percentage as a result.'
    elif hi - lo > 0.5: status, msg = 'uncertain', 'The likely range is very wide, so treat this as a weak signal.'
    return {'percent': round(100 * p), 'range_low': round(100 * lo), 'range_high': round(100 * hi), 'range_note': '80% range from re-training on resampled training people; it does not include scan-processing error',
            'status': status, 'status_message': msg, 'validated': validated, 'failed_checks': failed, 'mean_abs_z': mz,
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
            'validated': False, 'note': 'Not validated: no Alzheimer\'s cohort was used to build or test this. It compares the scan with hand-made textbook patterns (Braak staging), not with patient scans. It explains the score; it does not prove the disease.'}

def schizophrenia(res, data_dir):
    """Exploratory: how closely this scan's regional grey-matter pattern matches the literature pattern for schizophrenia
    (Shenton et al. 2001 review). Not a trained model; a similarity, not a probability."""
    p = Path(data_dir) / 'schizophrenia_pattern.json'
    if not p.exists(): return None
    pat = json.loads(p.read_text()); w = pat['weights']
    reg = res['regions']; ids = [r['region_id'] for r in reg]; z = np.array([r['z'] for r in reg], float)
    v = np.array([w.get(str(i), 0.0) for i in ids])
    part = _corr_parts(-z, v); sim = float(part.sum()); order = np.argsort(part)
    label = 'no clear match' if sim < 0.2 else ('weak match' if sim < 0.35 else 'moderate match')
    other = {}
    tp = Path(data_dir) / 'typical_patterns.json'
    if tp.exists():  # the patterns overlap (medial temporal lobe), so compare with the other two before trusting a match
        P = json.loads(tp.read_text())['patterns']
        other = {k: float(np.corrcoef(-z, np.array([P[k].get(str(i), 0.0) for i in ids]))[0, 1]) for k in ('parkinson', 'alzheimer')}
    overlap = bool(label != 'no clear match' and other and max(other.values()) >= sim)
    if overlap: label += ', but not specific'
    top = lambda ix: [{'region_id': ids[i], 'contribution': float(part[i])} for i in ix]
    grp = {}
    for name, info in pat['groups'].items():
        rx_ids = [i for i, x in zip(range(len(ids)), v) if x == info['weight']]
        if rx_ids: grp[name] = float(np.mean(-z[rx_ids]))
    return {'similarity': sim, 'label': label, 'match_percent': int(round(100 * max(0.0, sim))), 'group_shrinkage_z': grp,
            'other_similarity': other, 'not_specific': overlap, 'supports': top([i for i in order[::-1][:5] if part[i] > 0]), 'against': top([i for i in order[:3] if part[i] < 0]),
            'caveats': pat['caveats'], 'not_measured': pat['not_measured'], 'source': pat['source']}

def install(g):
    """Wrap run() in server/app.py so every analysis gets res['extras']."""
    orig = g['run']
    def run(path, age=None, sex=None):
        res = orig(path, age, sex)
        try: res['extras'] = build(res, g['DATA'])
        except Exception: res['extras'] = None
        try: res['why'] = why(res, g['DATA'])
        except Exception: res['why'] = None
        try: res['schizophrenia'] = schizophrenia(res, g['DATA'])
        except Exception: res['schizophrenia'] = None
        return res
    g['run'] = run
