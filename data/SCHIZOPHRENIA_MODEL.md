# Schizophrenia pattern model

**What it is:** a fixed regional pattern built from one published review, scored the same way as the Alzheimer's pattern. It is not trained on schizophrenia scans and it is not a diagnosis.

**Source:** Shenton ME, Dickey CC, Frumin M, McCarley RW. *A review of MRI findings in schizophrenia.* Schizophrenia Research 2001; 49(1-2): 1-52 (193 MRI studies, 1988 to August 2000). Table 1 gives the share of studies reporting a difference per brain region.

## How the pattern was built
Weight = share of studies that found a difference (Table 1), for regions we can measure as grey matter. Regions with under 40% of studies are left out; the occipital lobe is left out because the paper concludes it is not critical.

| Region group (AAL3) | Weight | Evidence in the paper |
| --- | --- | --- |
| Superior temporal gyrus | 1.00 | 12 of 12 studies of its grey matter |
| Medial temporal (hippocampus, parahippocampal, amygdala) | 0.74 | 36 of 49 studies |
| Rest of temporal lobe | 0.61 | 31 of 51 studies |
| Heschl / planum temporale | 0.60 | 6 of 10 studies |
| Prefrontal and orbitofrontal | 0.60 | 30 of 50 frontal lobe studies |
| Inferior parietal (supramarginal, angular, inferior parietal) | 0.60 | 9 of 15 parietal studies |
| Thalamus | 0.42 | 5 of 12 studies |
| Basal ganglia (caudate, putamen, pallidum) | -0.68 | 17 of 25 studies, mostly volume increases (often linked to antipsychotic drugs) |

In the app: score = correlation between a scan's grey-matter shrinkage per region and this pattern. Output is a similarity and a "pattern match %", not a probability.

## What it cannot do
- Lateral and third ventricles (enlarged in 80% and 73% of studies), the cavum septi pellucidi and the corpus callosum are not grey-matter regions in AAL3, so they are not measured.
- Left-right differences are not used.
- The temporal-lobe pattern overlaps with Alzheimer's (and with bipolar disorder, depression and PTSD, as the paper itself notes), so the app warns when the Alzheimer's or Parkinson's pattern matches at least as well.
- Effects in schizophrenia are small group averages; one scan cannot be classified reliably.

## How to test it on real scans
Use a dataset with schizophrenia patients and controls, for example OpenNeuro ds000030 (UCLA CNP). Check the column and value names in `participants.tsv`, then:
```
python scripts/scan_group_map.py --bids ../ds000030 --group-col diagnosis --sex-col gender --control CONTROL --patient SCHZ --out web/public/data/ucla_schz.json
python scripts/evaluate_pattern_dataset.py web/public/data/ucla_schz_matrix.npz
```
This writes `reports/pattern_evaluation.md` with the AUC, a 95% interval and a permutation p-value for each pattern. Put those real numbers in your slides. Do not add the schizophrenia scans to the Parkinson's training set.
