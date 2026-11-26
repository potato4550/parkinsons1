#!/usr/bin/env python3
"""Build the labeled scan dataset (data/labeled_scans.csv): one row per person with label, group, age, sex and scan path.
Sources (all CC0): ds005892 (HC / PD-NC / PD-MCI: BOTH classes, usable to train and test), ds004392 (58 Parkinson's patients, NO controls),
ds001907 (only the 9 healthy controls that have a T1 scan; its patients have no T1). The single-class sources are kept for checks such as
sensitivity, but must NOT be mixed with ds005892 for training: scanner/site would then perfectly predict the label.
label: 0 = healthy control, 1 = Parkinson's disease.
Usage:  python scripts/build_labeled_dataset.py --ds005892 ../ds005892 --ds001907 ../ds001907 [--features web/public/data/scan_group_effects_matrix.npz]
Optional --features adds the 166 measured region values (r001..r166) for people processed by scan_group_map.py -> data/labeled_features.csv."""
import argparse, glob, os, sys
import numpy as np, pandas as pd
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument('--ds005892'); ap.add_argument('--ds001907'); ap.add_argument('--ds004392'); ap.add_argument('--features'); a = ap.parse_args()
rows = []
def scan(root, sub, pattern):
    hits = sorted(glob.glob(os.path.join(root, sub, pattern)))
    return os.path.relpath(hits[0], root).replace('\\', '/') if hits else ''
if a.ds005892:
    d = pd.read_csv(Path(a.ds005892) / 'participants.tsv', sep='\t')
    for r in d.itertuples():
        rows.append(dict(dataset='ds005892', subject_id=r.participant_id, label=0 if r.group == 'Control' else 1, group=r.group,
                         age=r.age, sex=r.sex, scan_path=scan(a.ds005892, r.participant_id, 'anat/*T1w.nii.gz'),
                         license='CC0', source='https://openneuro.org/datasets/ds005892', use='train and test (both classes)'))
if a.ds001907:
    root = Path(a.ds001907)
    for sub in sorted(x.name for x in root.glob('sub-RC41*')):  # controls only; RC42* patients have no T1 scan in this dataset
        sc = scan(a.ds001907, sub, 'ses-1/anat/*T1w.nii.gz')
        if sc: rows.append(dict(dataset='ds001907', subject_id=sub, label=0, group='Control', age=np.nan, sex='', scan_path=sc, license='CC0',
                                source='https://openneuro.org/datasets/ds001907', use='controls only (no patient T1 at this site)'))
if a.ds004392:
    root = Path(a.ds004392); p = pd.read_csv(root / 'participants.tsv', sep='\t'); dx = pd.read_csv(root / 'phenotype/dx_deidentified.tsv', sep='\t')
    p = p.merge(dx, on='participant_id', how='left')
    for r in p.itertuples():
        rows.append(dict(dataset='ds004392', subject_id=r.participant_id, label=1, group={'PD normal cognition': 'PD-NC'}.get(r.Dx, r.Dx), age=round(r.age, 1),
                         sex={1: 'M', 0: 'F'}.get(r.sex, ''), scan_path=scan(a.ds004392, r.participant_id, 'ses-01/anat/*T1w.nii.gz'), license='CC0',
                         source='https://openneuro.org/datasets/ds004392', use='patients only (no controls at this site)'))
df = pd.DataFrame(rows); out = Path(__file__).resolve().parents[1] / 'data'; out.mkdir(exist_ok=True)
df.to_csv(out / 'labeled_scans.csv', index=False)
print(df.groupby(['dataset', 'group']).size().to_string(), '\nwrote', out / 'labeled_scans.csv', len(df), 'rows')
if a.features:
    m = np.load(a.features, allow_pickle=True); ids = [str(i) for i in m['ids']]
    feat = pd.DataFrame(m['Y'], columns=[f'r{i:03d}' for i in range(1, m['Y'].shape[1] + 1)]); feat.insert(0, 'subject_id', ids)
    j = df.merge(feat, on='subject_id', how='inner'); j.to_csv(out / 'labeled_features.csv', index=False)
    print('wrote', out / 'labeled_features.csv', len(j), 'rows with 166 region features')
