#!/usr/bin/env python3
"""Build web/public/data/schizophrenia_pattern.json: a literature-based regional pattern for schizophrenia.

Source: Shenton ME, Dickey CC, Frumin M, McCarley RW. A review of MRI findings in schizophrenia. Schizophr Res 2001;49(1-2):1-52
(PMC2812015, NIH author manuscript nihms166514). Table 1 gives, for each brain region, the share of MRI studies that reported a
difference between patients and controls. Weight rule used here:
  * weight = that share of studies (e.g. 0.74 = 74% of studies) for regions measurable as grey matter in AAL3;
  * only regions with at least 40% positive studies are used; occipital lobe (44%) is left out because the paper itself
    concludes the occipital lobe is not critical, and cerebellum (31%) is below the cut-off;
  * basal ganglia (68% of studies) get a NEGATIVE weight: the paper reports that most of these findings are volume INCREASES,
    often linked to antipsychotic treatment;
  * ventricles, corpus callosum and cavum septi pellucidi are not grey matter in AAL3, so this pipeline cannot measure them.
This is a hand-built pattern from a review, NOT a model trained on schizophrenia scans."""
import json, re
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
meta = pd.read_csv(ROOT / 'data/processed/region_metadata.csv')
RULES = [  # (regex on AAL3 region name, weight, group, evidence in the paper)
    (r'^Temporal Sup ', 1.00, 'Superior temporal gyrus', '12 of 12 studies of STG grey matter (Table 1: STG GM 100%)'),
    (r'^Heschl', 0.60, 'Heschl / planum temporale', '6 of 10 planum temporale studies (60%)'),
    (r'^(Hippocampus|ParaHippocampal|Amygdala)', 0.74, 'Medial temporal lobe', '36 of 49 studies (74%)'),
    (r'^(Temporal Mid|Temporal Inf|Temporal Pole|Fusiform)', 0.61, 'Rest of temporal lobe', '31 of 51 whole temporal lobe studies (61%)'),
    (r'^(Frontal Sup|Frontal Mid|Frontal Inf|Frontal Med Orb|Rectus|OFC)', 0.60, 'Prefrontal and orbitofrontal', '30 of 50 frontal lobe studies (60%)'),
    (r'^(SupraMarginal|Angular|Parietal Inf)', 0.60, 'Inferior parietal lobule', '9 of 15 parietal lobe studies (60%)'),
    (r'^Thal ', 0.42, 'Thalamus', '5 of 12 studies (42%)'),
    (r'^(Caudate|Putamen|Pallidum)', -0.68, 'Basal ganglia (volume INCREASE expected)', '17 of 25 studies (68%), mostly increases'),
]
weights, groups = {}, {}
for _, r in meta.iterrows():
    for rx, w, g, ev in RULES:
        if re.search(rx, str(r['region_name'])): weights[int(r['region_id'])] = w; groups[g] = {'weight': w, 'evidence': ev}; break
out = {'schema_version': '1', 'disease': 'schizophrenia', 'kind': 'literature_pattern', 'positive_weight_means': 'grey matter expected to be smaller than normal; negative weight means expected larger',
       'source': 'Shenton et al. 2001, Schizophrenia Research 49(1-2):1-52, Table 1 (review of 193 MRI studies, 1988 to Aug 2000)',
       'weights': {str(k): v for k, v in sorted(weights.items())}, 'groups': groups,
       'not_measured': ['lateral ventricles (80% of studies)', 'third ventricle (73%)', 'cavum septi pellucidi (92%)', 'corpus callosum (63%)', 'left-right asymmetry'],
       'caveats': ['Built from a 2001 literature review, not trained or validated on schizophrenia scans.', 'Effects in schizophrenia are small and found in group averages, so a single scan cannot be classified reliably.',
                   'The paper notes that smaller hippocampus and amygdala also occur in bipolar disorder, depression, PTSD and normal ageing, so this pattern is not specific.', 'Basal ganglia enlargement is often linked to antipsychotic medication.']}
(ROOT / 'web/public/data/schizophrenia_pattern.json').write_text(json.dumps(out, indent=1))
print(f'{len(weights)} regions weighted;', {g: v['weight'] for g, v in groups.items()})
