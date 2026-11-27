#!/usr/bin/env python3
"""Test the three literature patterns (schizophrenia, Parkinson, Alzheimer) on a labelled dataset, with no training.
Input: the *_matrix.npz that scan_group_map.py writes (Y regions, group 0 control / 1 patient, age, sex).
For every person the score is the correlation between (-z) and the pattern. The age/sex model is fitted on training-fold
controls only (5-fold, repeated), so the person being scored never influences their own z-score.
Reports AUC with a bootstrap 95% interval and a permutation p-value. Use it with a schizophrenia dataset, e.g. OpenNeuro
ds000030 (UCLA CNP):
  python scripts/scan_group_map.py --bids ../ds000030 --group-col diagnosis --sex-col gender --control CONTROL --patient SCHZ \\
      --out web/public/data/ucla_schz.json
  python scripts/evaluate_pattern_dataset.py web/public/data/ucla_schz_matrix.npz
(check the real column and value names in participants.tsv first). Writes reports/pattern_evaluation.md."""
import json, sys, warnings
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import covariates
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[1]; DATA = ROOT / 'web/public/data'
d = np.load(sys.argv[1], allow_pickle=True); Y, G = d['Y'], d['group'].astype(int); AGE, SEX = d['age'].astype(float), d['sex'].astype(float)
if min((G == 0).sum(), (G == 1).sum()) < 8: sys.exit('Need at least 8 scans per group.')
ids = list(range(1, Y.shape[1] + 1))
pats = {'Schizophrenia (Shenton 2001 review)': {int(k): v for k, v in json.load(open(DATA / 'schizophrenia_pattern.json'))['weights'].items()}}
tp = DATA / 'typical_patterns.json'
if tp.exists():
    P = json.load(open(tp))['patterns']
    for k, nm in (('parkinson', 'Parkinson (textbook pattern)'), ('alzheimer', 'Alzheimer (textbook pattern)')): pats[nm] = {int(i): v for i, v in P[k].items()}
V = {nm: np.array([w.get(i, 0.0) for i in ids]) for nm, w in pats.items()}

def corr(a, b): return 0.0 if a.std() < 1e-9 or b.std() < 1e-9 else float(np.corrcoef(a, b)[0, 1])

scores = {nm: np.zeros((10, len(G))) for nm in V}
for rep in range(10):
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(Y, G):
        cm = covariates.fit(Y[tr], G[tr], AGE[tr], SEX[tr]); Z = covariates.zscores(cm, Y[te], AGE[te], SEX[te])
        for nm, v in V.items(): scores[nm][rep, te] = [corr(-z, v) for z in Z]
rng = np.random.default_rng(0); rows = []
for nm in V:
    s = scores[nm].mean(0); auc = roc_auc_score(G, s)
    boot = []
    for _ in range(500):
        ix = np.r_[rng.choice(np.where(G == 0)[0], (G == 0).sum()), rng.choice(np.where(G == 1)[0], (G == 1).sum())]; boot.append(roc_auc_score(G[ix], s[ix]))
    perm = [roc_auc_score(rng.permutation(G), s) for _ in range(1000)]; p = (1 + sum(x >= auc for x in perm)) / 1001
    rows.append((nm, auc, np.percentile(boot, 2.5), np.percentile(boot, 97.5), p, s[G == 1].mean() - s[G == 0].mean()))
md = [f'# Pattern evaluation (n = {len(G)}: {(G == 0).sum()} controls, {(G == 1).sum()} patients)', '',
      'No model was trained: each person is scored by how well their regional grey-matter pattern matches a fixed pattern. AUC 0.5 = chance.', '',
      '| Pattern | AUC | 95% interval | Permutation p | Mean score patients minus controls |', '| --- | --- | --- | --- | --- |']
md += [f'| {n} | {a:.2f} | {lo:.2f} to {hi:.2f} | {p:.3f} | {dm:+.3f} |' for n, a, lo, hi, p, dm in rows]
md += ['', 'The pattern that matches the disease in this dataset should have the highest AUC. If the schizophrenia pattern is near 0.5 here, the review-based pattern does not hold up on these scans.']
(ROOT / 'reports').mkdir(exist_ok=True); (ROOT / 'reports/pattern_evaluation.md').write_text('\n'.join(md) + '\n'); print('\n'.join(md))
