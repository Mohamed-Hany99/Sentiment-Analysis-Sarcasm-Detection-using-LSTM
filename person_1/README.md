# Person 1 — Dataset Analysis, Label Engineering & Data Quality

**Project:** ECG-Based Multi-Label Cardiac Disease Classification Using Deep Learning
**Dataset:** PTB-XL v1.0.3 (PhysioNet, CC BY 4.0) — 12-lead ECG, 10 s per record

## What this part does
Maps every record's SCP codes to the five diagnostic superclasses and
produces the multi-hot labels the whole team trains on:

`CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]` (fixed order everywhere)

Only the 44 SCP codes flagged `diagnostic == 1` in `scp_statements.csv` are
used (MI 14, STTC 13, CD 11, HYP 5, NORM 1). Rhythm/form statements are
ignored. The mapping was independently re-derived and matches
`metadata_labels.csv` exactly (0 mismatches).

## Numbers that go in the report (corrected)
| | Records |
|---|---:|
| Total PTB-XL records | 21,799 |
| Excluded (no diagnostic superclass) | 411 |
| **Used for training/evaluation** | **21,388** |
| Train (strat_fold 1–8) | 17,084 |
| Validation (strat_fold 9) | 2,146 |
| Test (strat_fold 10) | 2,158 |

Percentages below use the **21,388 used records** as the denominator
(an earlier version divided by 21,799 — corrected in
`class_distribution.csv` and the chart):

| Class | Records | % of used |
|---|---:|---:|
| NORM | 9,514 | 44.48% |
| MI | 5,469 | 25.57% |
| STTC | 5,235 | 24.48% |
| CD | 4,898 | 22.90% |
| HYP | 2,649 | 12.39% |

Percentages sum to more than 100% because the task is multi-label:
5,144 used records carry more than one label
(1 label: 16,244 · 2 labels: 4,068 · 3 labels: 919 · 4 labels: 157).
Imbalance ratio (largest/smallest class) = 3.59.

Class prevalence is nearly identical across train/validation/test
(see `class_distribution_by_split.csv`), confirming the official
stratified folds work as intended. **No patient appears in more than one
split** (verified: overlap = 0 for every pair), so there is no patient
leakage. There are 18,869 unique patients; 2,111 have more than one
record (max 10) — that is expected, not duplication. There are no
duplicated `ecg_id` or signal filenames.

## Decisions (documented, not silently changed)
1. **411 records with no superclass** are excluded from all splits
   (Person 2's processed CSVs already reflect this).
2. **445 records labelled NORM + a disease class** (415 of them CD) are
   kept exactly as labelled, following the official PTB-XL superclass
   aggregation. Relabelling them now would change the data every model
   was trained on.
3. **SCP likelihood is not used as a filter**, again following the
   official aggregation. Note: 213 STTC assignments come from codes with
   likelihood 0; filtering them would drop STTC from 5,235 to 5,108 and
   diverge from the benchmark definition.
4. **Age = 300** in 293 records is PTB-XL's privacy coding for age > 89.
   Any age statistic must handle this (e.g. report median, or cap at 90);
   a raw mean is meaningless.

## Data-quality notes
- Missing values are concentrated in annotation columns that are only
  filled when the finding is present (`electrodes_problems` 99.86% empty,
  `pacemaker` 98.67%, noise columns 85–97%). Empty here means "not
  annotated", not corrupted data. `height`/`weight` are largely missing
  but are not used by any model.
- Signal-level quality checks (shape 12×1000, flat leads, NaNs) cannot be
  done from this folder because the WFDB signal files are not in the repo;
  they belong to Person 2's pipeline. An earlier notebook cell reported
  all 21,799 signal files "missing" simply because `records100/` was not
  downloaded locally — that is a path issue, not missing data.
- Strongest label co-occurrences: MI+CD 1,794 · STTC+HYP 1,509 ·
  MI+STTC 1,339 (full matrix in `label_cooccurrence.csv`).

## Files
- `01_dataset_analysis.ipynb` — analysis notebook (runs from the repo
  root or from this folder; raw `ptbxl_database.csv`/`scp_statements.csv`
  stay in the repo root, outputs are written here)
- `metadata_labels.csv` — full metadata + multi-hot labels (note: its
  `superclasses` column in the committed copy is alphabetically sorted —
  always use the binary NORM/MI/STTC/CD/HYP columns, in that fixed order;
  re-running the notebook regenerates it in CLASSES order)
- `labels.csv` — clean slim handover file (21,388 used records:
  ecg_id, patient_id, strat_fold, filename_lr, 5 binary labels, and
  `superclasses` listed in the fixed CLASSES order)
- `class_distribution.csv`, `class_distribution.png` — corrected
  distribution (percentages over the 21,388 used records)
- `class_distribution_by_split.csv` — per-split counts and percentages
- `label_cooccurrence.csv` — 5×5 co-occurrence matrix
- `label_cardinality.csv` — labels-per-record distribution
- `dataset_summary.json` — all headline numbers + decisions, machine-readable
- `demographics_by_class.csv` — age (median/IQR, age=300 excluded) and sex
  split per class; NORM patients are younger (median 54) than every
  disease class (median 67)
- `scp_code_frequency.csv` — every diagnostic SCP code, its superclass and
  record count (e.g. MI is mostly IMI 2,676 + ASMI 2,357; HYP is mostly
  LVH 2,132 of 2,649)

## Label-quality limitations (for the report)
- 74.3% of used records were validated by a human
  (`validated_by_human`); the rest carry autogenerated reports, so some
  label noise is expected.
- 291 records have a pacemaker annotation; only 14 of them carry a
  diagnostic superclass, the rest fall in the excluded 411 — paced rhythms
  are effectively out of scope for this classifier.
- Noise annotations (baseline drift 1,598 · static noise 3,260 · burst
  noise 613 · electrode problems 30) were not used to exclude records;
  the model must be robust to them.

## Citation
Wagner, P. et al. (2020). *PTB-XL, a large publicly available
electrocardiography dataset.* Scientific Data 7, 154.
Dataset: https://physionet.org/content/ptb-xl/1.0.3/ (CC BY 4.0).

## Handover to Person 2
Use the 21,388 labelled records, official strat_fold split
(1–8 / 9 / 10), class order above, and compute normalization statistics
on the training split only.

## Likely defense questions
- **Why exclude 411 records?** They carry no diagnostic superclass, so
  they have no label to train or evaluate against; keeping them would
  teach the model "no diagnosis" from unlabelled data.
- **Why multi-label, not multi-class?** 5,144 records (24%) have ≥2
  superclasses; softmax would force one diagnosis and contradict the
  cardiologists' annotations. Sigmoid + per-class thresholds matches
  the label structure.
- **NORM together with a disease — is that a labelling error?** It
  follows PTB-XL's official SCP→superclass aggregation (445 records,
  mostly NORM+CD); we kept the official labels instead of silently
  relabelling, and documented it.
- **Patient leakage?** Official strat_fold split; verified zero patient
  overlap between every pair of splits.
- **Class imbalance?** NORM 44.5% vs HYP 12.4% (ratio 3.6). Handled
  downstream with pos_weight / threshold tuning, and reported with
  macro metrics so rare classes are not hidden.
