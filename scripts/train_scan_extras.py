#!/usr/bin/env python3
"""Extra model work on the per-region grey-matter matrix (same input as train_scan_classifier.py):
  1. fair comparison of 5 models with the SAME cross-validation (folds balanced by group x sex; age/sex adjustment fitted inside each fold)
  2. probability calibration (Platt scaling on out-of-fold scores) so '70%' means closer to 70 in 100
  3. a confidence range (bootstrap of the training people) and an 'unusual scan' limit
Writes reports/model_comparison.md, reports/model_comparison.csv and web/public/data/scan_classifier_extra.json.
Usage: python scripts/train_scan_extras.py web/public/data/scan_group_effects_matrix.npz
Run train_scan_classifier.py and build_scan_reference.py first. Small data: treat every number as exploratory."""
import csv, json, sys, warnings
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import covariates
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[1]
d = np.load(sys.argv[1], allow_pickle=True); Y, G = d['Y'], d['group'].astype(int)
AGE, SEX = d['age'].astype(float), d['sex'].astype(float)
if min((G == 0).sum(), (G == 1).sum()) < 8: sys.exit('Need at least 8 scans per group.')
REPEATS, FOLDS = 10, 5
# folds are balanced by group AND sex, so a sex imbalance between patients and controls cannot leak into the folds unevenly
STRAT = G * 2 + np.nan_to_num(SEX).astype(int)
if np.bincount(STRAT).min() < FOLDS: STRAT = G  # a group x sex cell is too small to stratify on
MODELS = {  # name -> (factory, how to get a score)
    'Logistic regression': (lambda: LogisticRegression(C=0.01, max_iter=2000, class_weight='balanced'), 'proba'),
    'SVM (linear)': (lambda: SVC(kernel='linear', C=0.001, class_weight='balanced'), 'decision'),
    'SVM (RBF)': (lambda: SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced'), 'decision'),
    'Random forest': (lambda: RandomForestClassifier(200, min_samples_leaf=2, class_weight='balanced', random_state=0, n_jobs=-1), 'proba'),
    'KNN (k=5)': (lambda: KNeighborsClassifier(5), 'proba'),
}

def features(tr, te):
    cm = covariates.fit(Y[tr], G[tr], AGE[tr], SEX[tr])
    Ztr, Zte = covariates.zscores(cm, Y[tr], AGE[tr], SEX[tr]), covariates.zscores(cm, Y[te], AGE[te], SEX[te])
    mu, sd = Ztr.mean(0), np.maximum(Ztr.std(0), 1e-6)
    return (Ztr - mu) / sd, (Zte - mu) / sd

def cv(name, seed):
    make, kind = MODELS[name]; s = np.zeros(len(G))
    for tr, te in StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(Y, STRAT):
        Xtr, Xte = features(tr, te); m = make().fit(Xtr, G[tr])
        s[te] = m.predict_proba(Xte)[:, 1] if kind == 'proba' else m.decision_function(Xte)
    return s, (s > (0.5 if kind == 'proba' else 0.0)).astype(int)

rows, oof_lr = [], []
for name in MODELS:
    m = {k: [] for k in ('auc', 'bal', 'sens', 'spec')}
    for rep in range(REPEATS):
        s, pred = cv(name, rep)
        m['auc'].append(roc_auc_score(G, s)); m['bal'].append(balanced_accuracy_score(G, pred))
        m['sens'].append(((pred == 1) & (G == 1)).sum() / (G == 1).sum()); m['spec'].append(((pred == 0) & (G == 0)).sum() / (G == 0).sum())
        if name == 'Logistic regression': oof_lr.append(s)
    rows.append({'model': name, **{k: (float(np.mean(v)), float(np.std(v))) for k, v in m.items()}}); print(name, f"AUC {rows[-1]['auc'][0]:.2f}")
best = max(rows, key=lambda r: r['auc'][0]); lr = rows[0]
close = best['model'] != lr['model'] and best['auc'][0] - lr['auc'][0] < max(best['auc'][1], lr['auc'][1], 0.03)
note = (f"{best['model']} has the highest mean AUC ({best['auc'][0]:.2f}), but the gap to logistic regression is within run-to-run noise, so we keep logistic regression: it is simple and each region's contribution can be explained." if close
        else f"{best['model']} has the highest mean AUC ({best['auc'][0]:.2f}). " + ('It is also the model used in the app.' if best['model'] == lr['model'] else 'The app still uses logistic regression because its result can be explained region by region; consider switching if the gap holds on more data.'))
(ROOT / 'reports').mkdir(exist_ok=True)
f = lambda t: f'{t[0]:.2f} ± {t[1]:.2f}'
md = [f"# Model comparison (n = {len(G)}: {(G == 0).sum()} controls, {(G == 1).sum()} patients)", '',
      f'Same data, same {FOLDS}-fold cross-validation repeated {REPEATS} times, age/sex adjustment fitted inside every fold. Values are mean ± standard deviation over the repeats. Sensitivity = patients correctly flagged, specificity = controls correctly cleared.', '',
      '| Model | AUC | Sensitivity | Specificity | Balanced accuracy |', '| --- | --- | --- | --- | --- |']
md += [f"| {r['model']} | {f(r['auc'])} | {f(r['sens'])} | {f(r['spec'])} | {f(r['bal'])} |" for r in rows]
with open(ROOT / 'reports/model_comparison.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['model', 'auc_mean', 'auc_sd', 'sens_mean', 'sens_sd', 'spec_mean', 'spec_sd', 'bal_mean', 'bal_sd'])
    for r in rows: w.writerow([r['model']] + [round(x, 4) for k in ('auc', 'sens', 'spec', 'bal') for x in r[k]])

# --- calibration: Platt scaling on out-of-fold logistic-regression scores (averaged over repeats)
p = np.clip(np.mean(oof_lr, 0), 1e-4, 1 - 1e-4); lg = np.log(p / (1 - p))
platt = LogisticRegression(C=1e6, max_iter=1000).fit(lg[:, None], G); a, b = float(platt.coef_[0, 0]), float(platt.intercept_[0])
cal = np.zeros(len(G))
for tr, te in StratifiedKFold(FOLDS, shuffle=True, random_state=0).split(lg[:, None], G):  # honest estimate of the calibrated score
    cal[te] = LogisticRegression(C=1e6, max_iter=1000).fit(lg[tr, None], G[tr]).predict_proba(lg[te, None])[:, 1]
brier_raw, brier_cal = float(brier_score_loss(G, p)), float(brier_score_loss(G, cal))
order = np.argsort(cal); bins = np.array_split(order, 3)
md += ['', f'**Best model:** {note}', '', '## Calibration of the percentage', '',
       f'Brier score (lower is better): raw {brier_raw:.3f} → calibrated {brier_cal:.3f} (calibrated value measured with cross-validation). Predicted percentage versus how many people in that group really were patients:', '',
       '| Group (low → high score) | Average predicted | Actually patients |', '| --- | --- | --- |']
md += [f"| {['Lowest third', 'Middle third', 'Highest third'][i]} | {100 * cal[ix].mean():.0f}% | {100 * G[ix].mean():.0f}% |" for i, ix in enumerate(bins)]
md += ['', 'With so few people these bins are rough; the main point is whether predicted and actual rise together.']

# --- confidence range: bootstrap the training people (final age/sex model fixed), refit the logistic regression each time
cm = covariates.fit(Y, G, AGE, SEX); Z = covariates.zscores(cm, Y, AGE, SEX); rng = np.random.default_rng(0); W, B = [], []
idx0, idx1 = np.where(G == 0)[0], np.where(G == 1)[0]
for _ in range(200):
    ix = np.r_[rng.choice(idx0, len(idx0)), rng.choice(idx1, len(idx1))]; mu, sd = Z[ix].mean(0), np.maximum(Z[ix].std(0), 1e-6)
    m = LogisticRegression(C=0.01, max_iter=2000, class_weight='balanced').fit((Z[ix] - mu) / sd, G[ix]); c = m.coef_[0] / sd
    W.append(np.round(c, 5).tolist()); B.append(float(m.intercept_[0] - (c * mu).sum()))
# --- 'unusual scan' limit: mean |z| over regions, seen across the training scans
mz = np.abs(Z).mean(1); ood = {'mean': float(mz.mean()), 'sd': float(max(mz.std(), 1e-6))}; ood['limit'] = ood['mean'] + 3.5 * ood['sd']
out = {'schema_version': '1', 'n': int(len(G)), 'platt': {'a': a, 'b': b}, 'cv_brier_raw': brier_raw, 'cv_brier_calibrated': brier_cal,
       'best_model': best['model'], 'comparison': [{'model': r['model'], 'auc': r['auc'][0], 'sensitivity': r['sens'][0], 'specificity': r['spec'][0]} for r in rows],
       'boot': {'w': W, 'b': B}, 'ood': ood}
(ROOT / 'reports/model_comparison.md').write_text('\n'.join(md) + '\n')
dst = ROOT / 'web/public/data/scan_classifier_extra.json'; dst.write_text(json.dumps(out))
print('\n'.join(md)); print('Wrote', dst)
