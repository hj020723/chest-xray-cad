# Data preparation and prediction files

[Project home](../README.md) · [Reproduction guide](reproduction_guide.md) · [Validation analysis](validation_analysis.md)

The GitHub release includes trained weights, calibration parameters, decision thresholds, and aggregate results. Patient and image identifiers, source images, per-image predictions, and split manifests stay local. You can run the [dashboard](../serving/README.md) with one authorized, de-identified frontal X-ray.

## Inputs by task

| Task | Included in the repository | Prepare locally |
|---|---|---|
| Run ensemble inference | [Both model checkpoints](../checkpoints/final/), [calibration parameters](../reports/calibration/), [thresholds](../reports/operating_points/thresholds_oof.csv) | One frontal chest X-ray |
| Recalculate thresholds and ranking metrics | Platt coefficients and [reference metrics](../reports/disease_level_analysis/) | Out-of-fold (OOF) predictions for both models and matching test predictions |
| Refit calibration parameters | [Calibration code](../src/cxr_cad/calibration/) | Both OOF tables and `data/train_val_list_NIH.txt` |
| Regenerate OOF predictions | [Cross-validation summaries](../reports/cross_validation/) | Fold manifests, validation images, official Train/Val list, five fold checkpoints per model |
| Repeat training and test evaluation | [Split settings](../splits/split_metadata.json) and [training configuration](../configs/training.json) | NIH images, metadata, split lists, and [locally generated manifests](reproduction_guide.md#data-checks-and-splits) |
| Analyze errors and subgroups | Thresholds and [aggregate results](../reports/validation/) | Local test predictions and a copy joined with age, gender, and view position |
| Regenerate reliability diagrams | [Bin statistics](../reports/validation/reliability_bins.csv) for comparison | Local test manifest and raw, temperature-scaled, and Platt-calibrated predictions |

## Local data layout

Get the metadata and official split lists from the [NIH dataset](https://nihcc.app.box.com/v/ChestXray-NIHCC). If you use the [224 × 224 PNG release](https://www.kaggle.com/datasets/khanfashee/nih-chest-x-ray-14-224x224-resized), check that filenames match the `Image Index` field in the metadata. All commands and paths assume the repository root as the working directory.

```text
data/
├── Data_Entry_2017.csv
├── train_val_list_NIH.txt
├── test_list_NIH.txt
└── images-224/             # One PNG per Image Index
```

Each list contains one filename per line. The [manifest reader](../src/cxr_cad/data/manifests.py) skips blank lines and rejects empty split lists or duplicate filenames. The [quality checks](../src/cxr_cad/data/check_quality.py) compare the image files, metadata, and official lists.

Prepare the following files only for the analyses you plan to run.

- `data/test_predictions_with_metadata.csv` contains the predictions and metadata used for subgroup analysis. See [required columns and validation rules](#analysis-inputs).
- `data/nih_review_images/` holds the PNGs named in the local `error_cases.csv` produced by [subgroup analysis](#analysis-inputs).
- `data/external/CheXpert-v1.0-small/` is the example location for [external validation](validation_analysis.md#chexpert-external-validation).

## Official splits and patient overlap

| Split | Images | Patients | Purpose |
|---|---:|---:|---|
| Train/Val | 86,524 | 28,008 | Five-fold cross-validation and final training |
| Test | 25,596 | 2,797 | Evaluation after model and threshold selection |
| **Total** | **112,120** | **30,805** | Official NIH split |

We used GroupKFold with `Patient ID` as the grouping key within the official Train/Val set. Each local directory from `splits/fold_1/` through `splits/fold_5/` contains a `train.csv` and a `val.csv`. Each patient and image appears in exactly one validation fold. Training and validation patients are disjoint within each fold. The official Train/Val and Test sets also share no patients.

[Split configuration](../splits/split_metadata.json) · [Fold integrity checks](../reports/groupkfold/fold_integrity_report.csv) · [Prevalence by disease](../reports/groupkfold/fold_disease_distribution.csv)

**Regenerating manifests.** [Split preparation](../src/cxr_cad/data/prepare_splits.py) writes the fold CSVs, split configuration, and integrity reports. [Final training](../src/cxr_cad/training/train_final.py) writes `final_trainval.csv`, and [NIH evaluation](../src/cxr_cad/evaluation/evaluate_nih.py) writes `final_test.csv`. Final training with `--dry-run` leaves the files unchanged.

## Labels and column order

Each local split manifest has **16 columns** covering `Image Index`, `Patient ID`, and the 14 diseases below. An image can have multiple positive labels. Each label is 0 or 1. All 14 values are 0 for `No Finding`.

| Position | Label | Position | Label |
|---:|---|---:|---|
| 1 | `Atelectasis` | 8 | `Pneumothorax` |
| 2 | `Cardiomegaly` | 9 | `Consolidation` |
| 3 | `Effusion` | 10 | `Edema` |
| 4 | `Infiltration` | 11 | `Emphysema` |
| 5 | `Mass` | 12 | `Fibrosis` |
| 6 | `Nodule` | 13 | `Pleural_Thickening` |
| 7 | `Pneumonia` | 14 | `Hernia` |

The `DISEASES` list in [constants.py](../src/cxr_cad/constants.py) defines the model output order. NIH labels come from automated extraction of radiology reports. They describe the whole image and cannot establish lesion location.

## Compressed prediction files

### Cross-validation predictions

The [locally generated OOF files](reproduction_guide.md#regenerate-fold-predictions) for DenseNet-121 and EfficientNet-B0 each contain **86,524 rows × 45 columns**. Each file adds the validation fold number (`Fold`) and 14 pairs of `logit_<Disease>` and `prob_<Disease>` columns to the 16 manifest columns. The model that scored each image had no training data from that patient.

### Official test predictions

The [NIH evaluator](reproduction_guide.md#nih-test-evaluation) writes a full prediction CSV. A compact copy with Platt probabilities alone contains **25,596 rows × 58 columns**. Replace `<Disease>` with the exact label from the table above.

| Columns | Count | Contents |
|---|---:|---|
| `Image Index`, `Patient ID` | 2 | Image and patient identifiers |
| Disease labels | 14 | NIH reference labels |
| `densenet121_platt_<Disease>` | 14 | Calibrated DenseNet-121 probabilities |
| `efficientnet_b0_platt_<Disease>` | 14 | Calibrated EfficientNet-B0 probabilities |
| `soft_voting_ensemble_platt_<Disease>` | 14 | Arithmetic mean of the two calibrated probabilities |

Optionally create a compact reference from a two-model evaluation by running the following in the repository root. The legacy filename contains `public`, but this file still links images, patients, and labels. Keep it local.

```python
from pathlib import Path

import pandas as pd

from cxr_cad.data.manifests import SPLIT_COLUMNS
from cxr_cad.evaluation.artifacts import MODELS, platt_columns

folder = Path("reports/test_evaluation")
columns = SPLIT_COLUMNS + [col for model in MODELS for col in platt_columns(model)]
predictions = pd.read_csv(
    folder / "test_predictions.csv",
    usecols=columns,
    dtype={"Image Index": "string", "Patient ID": "string"},
)
predictions[columns].to_csv(folder / "test_predictions_public.csv.gz", index=False)
```

## Analysis inputs

Both commands default to `data/test_predictions_with_metadata.csv` and require different columns. Use `--csv` to select another file.

| Analysis | Required columns |
|---|---|
| [Subgroups and error cases](../src/cxr_cad/evaluation/analyze_subgroups.py) | Image and patient IDs, 14 labels, 14 ensemble Platt probabilities, `Patient Age (years)`, `Patient Gender`, `View Position` |
| [Reliability diagrams](../src/cxr_cad/evaluation/plot_reliability.py) | `Image Index`, 14 labels, 42 probabilities matching `soft_voting_ensemble_{raw,temperature,platt}_<Disease>` |

For subgroup analysis, join on `Image Index` to retain one row per image. Joining on patient ID alone can duplicate rows when patients have multiple images. The image set, patient IDs, and labels must match the reference predictions. Use `--reference` to select the source explicitly. By default, subgroup analysis looks for the local [compact reference](#official-test-predictions), then falls back to `reports/test_evaluation/test_predictions.csv`. The maximum allowed absolute difference in ensemble probabilities is 0.000001.

Reliability diagrams require exactly the 25,596 unique `Image Index` values in the official test manifest. You can view the [saved diagrams](../reports/validation/reliability.png) and [bin statistics](../reports/validation/reliability_bins.csv) directly.

The compact reference omits demographics, acquisition details, raw and temperature-scaled probabilities, and flipped views. Use the full `reports/test_evaluation/test_predictions.csv` from a two-model evaluation to plot calibration curves.

## Before sharing

Review [Git exclusions](../.gitignore) and inspect the staged changes before pushing. Keep raw data, manifests, prediction tables, case lists, and image overlays local. Even after removing demographic columns, patient IDs and image filenames can link records. Review the applicable dataset terms and [source attribution](../README.md#data-sources-and-citation) before sharing results.
