# Labeled scan dataset

`data/labeled_scans.csv` lists every person used or considered in this project, with a diagnosis label and the path of their T1-weighted MRI.
Built by `scripts/build_labeled_dataset.py` from public OpenNeuro datasets. All three are CC0 (public domain). The scan images themselves are not stored in this repo.

## Columns
| column | meaning |
|---|---|
| dataset | source dataset |
| subject_id | person id in that dataset |
| label | 0 = healthy control, 1 = Parkinson's disease |
| group | Control, PD-NC (normal cognition), PD-MCI (mild cognitive impairment), PDD (Parkinson's dementia) |
| age, sex | as recorded by the dataset (blank if not available) |
| scan_path | T1w scan path inside the dataset folder |
| use | what this source can safely be used for |

## Sources
| dataset | people | labels | use |
|---|---|---|---|
| [ds005892](https://openneuro.org/datasets/ds005892) | 55 | 22 Control, 18 PD-NC, 15 PD-MCI | **train and test** (has both classes) |
| [ds004392](https://openneuro.org/datasets/ds004392) | 58 | 36 PD-MCI, 13 PD-NC, 9 PDD | patients only: sensitivity checks |
| [ds001907](https://openneuro.org/datasets/ds001907) | 9 | 9 Control | controls only: specificity checks (its patients have no T1 scan) |

Labels are the diagnoses supplied by each dataset's authors; they were not re-checked here.

## Important limits
- Only ds005892 has both classes from one scanner, so only it can train or fairly test a classifier. Do not mix the single-class sources into training: scanner and site differences would then predict the label perfectly and fake a high accuracy.
- ds005892 sex balance by group (counts):
| group   |   F |   M |
|:--------|----:|----:|
| Control |  15 |   7 |
| PD-MCI  |   4 |  11 |
| PD-NC   |   7 |  11 |
- Ages are similar across groups (about 66 to 71), but the groups are small, so age and sex are adjusted in the model.
- A second same-scanner dataset with both patients and controls (for example PPMI, which needs a free access application) is the proper way to validate on new people.

## Adding measured features
Run `scan_group_map.py` (see README_MRI.md), then `python scripts/build_labeled_dataset.py --ds005892 ../ds005892 --features web/public/data/scan_group_effects_matrix.npz` to also write `data/labeled_features.csv`: the same table plus 166 grey-matter values per person (columns r001 to r166).
