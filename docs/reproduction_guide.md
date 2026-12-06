# Reproducing the CXR-CAD experiments

[Project home](../README.md) · [Data and labels](data_description.md) · [Experiment results](experiment_report.md) · [Validation and error analysis](validation_analysis.md) · [File renames](file_renames.md)

Run all commands from the **repository root**, which contains [`pyproject.toml`](../pyproject.toml). The examples use Bash. Run each Python module with `python -m` followed by its fully qualified name.

| Goal | Required inputs | Where to start |
|---|---|---|
| Recalculate the published thresholds and per-disease metrics | Local OOF and test predictions with matching calibration coefficients | [Recalculate metrics from saved predictions](#recalculate-metrics-from-saved-predictions) |
| Analyze a single image | One frontal chest X-ray in PNG or JPEG format | [API and dashboard](../serving/README.md) |
| Check the data and train the models | NIH images, metadata, and official split lists | [Training environment](#training-environment) |
| Refit calibration parameters from saved out-of-fold (OOF) predictions | Both combined OOF files and the official Train/Val list | [OOF extraction and calibration](#oof-extraction-and-calibration) |
| Repeat inference with the bundled final weights | All 25,596 NIH test images, metadata, and both official split lists | [NIH test evaluation](#nih-test-evaluation) |

## Recalculate metrics from saved predictions

The GitHub release contains [aggregate performance tables](../reports/test_evaluation/test_summary.csv). To recalculate metrics, first obtain or generate matching predictions locally. Keep these files out of Git.

- Place each model’s combined [OOF predictions](#regenerate-fold-predictions) in `reports/oof/<model>/<model>_oof.csv.gz`. Use `densenet121` and `efficientnet_b0` as the model names.
- Use [Platt coefficients](../reports/calibration/) fitted to those OOF predictions. For new training runs, follow [the new experiment workflow](#calculate-metrics-for-a-new-experiment).
- Supply the full `reports/test_evaluation/test_predictions.csv` from [two-model evaluation](#nih-test-evaluation) or an authorized [compact copy](data_description.md#official-test-predictions) from the same experiment.

With those files in place, CSV analysis runs without the original images, a GPU, or PyTorch. Skip the installation step if you already have the training environment.

### Analysis environment

Use Python 3.10 or later. These commands create a separate virtual environment for CSV analysis.

```bash
python -m venv build/venv-csv
source build/venv-csv/bin/activate
python -m pip install numpy pandas scikit-learn
python -m pip install -e . --no-deps
```

In Windows PowerShell, replace the second line with `.\build\venv-csv\Scripts\Activate.ps1`.

### Calculate and check the results

The first command selects thresholds from out-of-fold predictions. Each image was scored by a model trained on the other folds. The command then applies the thresholds to the test predictions. The second command calculates per-disease ranking metrics from the same test predictions and joins them to the first command’s results.

```bash
python -m cxr_cad.evaluation.select_operating_points --output-dir build/operating_points
python -m cxr_cad.evaluation.analyze_disease_metrics --operating-points build/operating_points/test_operating_points.csv --output-dir build/disease_metrics
```

Both commands write to `build/`, leaving the published reports intact. Rerunning a command updates the files in its output directory.

| Output file | Reference result from the original experiment |
|---|---|
| `build/operating_points/thresholds_oof.csv` | 126 rows covering 3 model configurations × 14 diseases × 3 criteria |
| `build/operating_points/operating_points_summary.csv` | Mean ensemble sensitivity of 0.8316 and specificity of 0.6206 at the Youden J thresholds |
| `build/disease_metrics/test_disease_ranking_summary.csv` | Mean AUROC of 0.8083 and average precision of 0.2744 for `soft_voting_ensemble` |

Compare the outputs with the [operating point summary](../reports/operating_points/operating_points_summary.csv) and [ranking metrics summary](../reports/disease_level_analysis/test_disease_ranking_summary.csv). Retraining, preprocessing, and package versions can change the results.

Both commands prefer `reports/test_evaluation/test_predictions_public.csv.gz` when present and otherwise read `test_predictions.csv` in the same directory. To avoid using an older compact file, [specify the test CSV directly](#calculate-metrics-for-a-new-experiment).

## Training environment

The original experiments ran on Linux with Python 3.12.14, PyTorch 2.6.0+cu124, and torchvision 0.21.0+cu124. The commands below install the CUDA 12.4 packages on Linux using `uv`. If the analysis environment is active, run `deactivate` first.

```bash
uv venv .venv --python 3.12 --seed
source .venv/bin/activate
uv pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m cxr_cad.training.train_cv --help
```

- In Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`.
- For CPU runs or other platforms, adjust the CUDA-specific PyTorch and torchvision entries in [requirements.txt](../requirements.txt) to match your system.
- An editable installation uses the [source package](../src/cxr_cad/) in the current checkout. If you move the repository, rerun `python -m pip install -e . --no-deps` from the new location.

Check the installed versions and confirm whether PyTorch can access the GPU.

```bash
python - <<'PY'
import cv2, numpy, pandas, scipy, sklearn, torch, torchvision

for module in (torch, torchvision, numpy, pandas, sklearn, scipy, cv2):
    print(module.__name__, module.__version__)
print("CUDA", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU", torch.cuda.get_device_name(0))
PY
```

## Data checks and splits

Follow the [data guide](data_description.md) to prepare the original files in the local `data/` directory.

```text
data/
├── Data_Entry_2017.csv
├── train_val_list_NIH.txt
├── test_list_NIH.txt
└── images-224/             # 224 × 224 PNG files with the original NIH filenames
```

```bash
python -m cxr_cad.data.check_quality
python -m cxr_cad.data.check_brightness
```

The first command updates the [quality report](../reports/data_quality/data_quality_report.txt) and the list of issues. The second writes brightness statistics for all images and flags Train/Val images with extreme brightness for review in `reports/brightness/`. Both leave the original images intact.

### Regenerate split manifests only if needed

The GitHub release includes [split metadata](../splits/split_metadata.json) and aggregate checks. Run this command on a fresh checkout before training or evaluating the NIH test set. It needs the metadata and both official lists. It groups patients into five folds within the official Train/Val set and rewrites local fold CSVs, split metadata, and fold integrity reports. Skip it if you already have the matching local manifests.

```bash
python -m cxr_cad.data.prepare_splits
```

| Step | Files created or updated |
|---|---|
| `prepare_splits` | `train.csv` and `val.csv` in `splits/fold_1/` through `fold_5/`, `splits/split_metadata.json`, and [fold integrity reports](../reports/groupkfold/) |
| `train_final` during training | `splits/final_trainval.csv` |
| `evaluate_nih` during test evaluation | `splits/final_test.csv` |

Use the [split integrity report](../reports/groupkfold/fold_integrity_report.csv) to verify that no patient appears in both training and validation within a fold and that every image and patient appears in exactly one validation fold.

### Prepare images for the optional CLAHE experiment

The final models use the original image intensities. To measure the effect of contrast-limited adaptive histogram equalization (CLAHE), create a separate image directory with the following command and pass `--clahe` during cross-validation.

```bash
python -m cxr_cad.data.precompute_clahe \
  --input-dir data/images-224 --output-dir data/images-224-clahe \
  --clip-limit 2.0 --grid-x 8 --grid-y 8
```

## Cross-validation

The [default training configuration](../configs/training.json) sets the random seed to 42, the batch size to 32, the training limit to 30 epochs, and early stopping patience to 5 epochs. The first run downloads pretrained ImageNet weights if they are missing from the cache.

Run both configurations below to reproduce the final ensemble. Omitting `--folds` runs all five folds.

```bash
python -m cxr_cad.training.train_cv --model densenet121 --gamma 0 --run-tag cv
python -m cxr_cad.training.train_cv --model efficientnet_b0 --gamma 0 --run-tag cv_off
```

To reproduce the gamma and CLAHE comparisons, add these three runs. The last command requires the CLAHE images prepared earlier.

```bash
python -m cxr_cad.training.train_cv --model densenet121 --gamma 1 --run-tag cv
python -m cxr_cad.training.train_cv --model densenet121 --gamma 2 --run-tag cv
python -m cxr_cad.training.train_cv --model densenet121 --gamma 0 --clahe --run-tag cv_clahe
```

For a quick smoke test, use `--folds 1 --epochs 1 --max-train-batches 2 --max-val-batches 2 --run-tag smoke`. Exclude runs that process only a subset of the batches from the reported results.

### Use new fold metrics in later steps

Cross-validation saves each fold’s `best_model.pth` under `checkpoints/training/` and each run’s metrics under `reports/training/`. Rerunning the same model, gamma, and run tag reuses these paths.

| Model | Fold metrics generated by the commands above |
|---|---|
| DenseNet-121 | `reports/training/densenet121/gamma_0/cv/fold_metrics.csv` |
| EfficientNet-B0 | `reports/training/efficientnet_b0/gamma_0/cv_off/fold_metrics.csv` |

Final training and OOF extraction read the [published cross-validation summaries](../reports/cross_validation/) by default. The commands above leave those summaries unchanged. In particular, the published EfficientNet-B0 checkpoint paths refer to historical run tags such as `cv_off_gpu0`. To use **new fold metrics**, supply `--cv-fold-metrics` for final training and `--fold-metrics` for OOF extraction as shown below.

## Final training

Start with the published summaries to check the splits, patient separation from the test set, image directory, and epoch count. The checks require the same images, patient IDs, and labels across all five partitions. Each image must appear in exactly one validation fold. A `--dry-run` skips model construction and leaves the split manifests untouched.

```bash
python -m cxr_cad.training.train_final --model densenet121 --dry-run
python -m cxr_cad.training.train_final --model efficientnet_b0 --dry-run
```

By default, the script multiplies the mean best epoch across folds by 0.8 and rounds to the nearest integer. The published summaries yield 4 epochs for DenseNet-121 and 3 for EfficientNet-B0. Both use gamma 0 with CLAHE disabled.

These commands use the new cross-validation results and the `reproduction` run tag. To use the published summaries, omit `--cv-fold-metrics` and the path that follows it.

```bash
python -m cxr_cad.training.train_final --model densenet121 --run-tag reproduction \
  --cv-fold-metrics reports/training/densenet121/gamma_0/cv/fold_metrics.csv
python -m cxr_cad.training.train_final --model efficientnet_b0 --run-tag reproduction \
  --cv-fold-metrics reports/training/efficientnet_b0/gamma_0/cv_off/fold_metrics.csv
```

Training writes the new weights to `checkpoints/final/<model>/gamma_0/reproduction/final_model.pth`. The script protects the bundled weights under the default `final_off` tag from accidental overwrites. To resume an interrupted run, use the same tag and pass its `last_checkpoint.pth` path to `--resume`. Use `--overwrite` only when you intend to replace existing weights.

## OOF extraction and calibration

### Regenerate fold predictions

Skip extraction only if matching OOF predictions are already available locally. Otherwise, use the official Train/Val list, the [local fold manifests](#data-checks-and-splits), the corresponding validation images, and the 10 checkpoints from [cross-validation](#cross-validation) (5 per model). The bundled final weights cannot reproduce held-out fold predictions.

```bash
python -m cxr_cad.calibration.extract_oof --model densenet121 --device cuda:0 \
  --fold-metrics reports/training/densenet121/gamma_0/cv/fold_metrics.csv --output-dir build/oof
python -m cxr_cad.calibration.extract_oof --model efficientnet_b0 --device cuda:0 \
  --fold-metrics reports/training/efficientnet_b0/gamma_0/cv_off/fold_metrics.csv --output-dir build/oof
```

The extractor requires a distinct checkpoint for each fold and checks the model, fold, and label order when the checkpoint includes that metadata. It loads tensor weights with PyTorch’s `weights_only=True`.

Each `build/oof/<model>/` directory contains the individual fold files and a combined `<model>_oof.csv.gz` file. For CPU inference, use `--device cpu`.

### Refit calibration parameters

Use the training environment. **The official `data/train_val_list_NIH.txt` file is required.** The script checks the OOF image IDs against all 86,524 entries in the Train/Val list without reading test labels.

```bash
python -m cxr_cad.calibration.fit_calibrators \
  --models densenet121 efficientnet_b0 --oof-dir build/oof --output-dir build/calibration
```

Omit `--oof-dir build/oof` if you have already placed both combined prediction files under `reports/oof/`. The script writes the calibration parameters as JSON, per-disease Platt coefficients as CSV, and a CSV summary of the fitting losses to `build/calibration/<model>/`.

## NIH test evaluation

To evaluate the [bundled final weights](../checkpoints/final/), use the included calibration JSON files and prepare the NIH metadata, both official split lists, and all 25,596 test images. The evaluator uses `splits/final_trainval.csv` to check patient separation.

If you skipped final training, run [split preparation](#regenerate-split-manifests-only-if-needed) and then create the local Train/Val manifest with the same checks used by `train_final`. This step requires no training images or model fitting.

```bash
python - <<'PYTHON'
from cxr_cad.training.train_final import load_complete_trainval, verify_test_patient_separation

train_val, output = load_complete_trainval()
verify_test_patient_separation(train_val)
train_val.to_csv(output, index=False)
PYTHON
```

> **Before running the evaluation**
> The evaluator reads `checkpoints/final/<model>/gamma_0/final_off/final_model.pth` and `reports/calibration/<model>/calibration_parameters.json`. It rewrites `splits/final_test.csv` and the summary, per-disease metrics, metadata, and full predictions in `reports/test_evaluation/`. Run it in a separate copy of the repository to preserve existing results.

```bash
python -m cxr_cad.evaluation.evaluate_nih \
  --models densenet121 efficientnet_b0 --device cuda:0 --batch-size 64 --num-workers 4
```

The default run also evaluates horizontal-flip test-time augmentation (TTA). Add `--no-tta` to evaluate only the original orientation. Use `--device cpu` for CPU inference.

### Calculate metrics for a new experiment

1. **Use matching inputs.** The evaluator and operating point script do not automatically select the `reproduction` tag or new files under `build/`. In a separate checkout, place each model’s new weights at the `final_off` path above, its calibration files in `reports/calibration/<model>/`, and its combined OOF predictions in `reports/oof/<model>/`. The operating point script reads `platt_parameters.csv` from the model’s calibration directory.
2. **Evaluate both models together.** The evaluation command above writes the full predictions to `reports/test_evaluation/test_predictions.csv`. If a local `test_predictions_public.csv.gz` already exists, it remains unchanged and takes precedence by default.
3. **Specify the new prediction file explicitly.** Pass the same file to both commands to keep the new results separate from the published predictions.

```bash
python -m cxr_cad.evaluation.select_operating_points \
  --test-csv reports/test_evaluation/test_predictions.csv --output-dir build/new_operating_points
python -m cxr_cad.evaluation.analyze_disease_metrics \
  --predictions reports/test_evaluation/test_predictions.csv \
  --operating-points build/new_operating_points/test_operating_points.csv \
  --output-dir build/new_disease_metrics
```

Selecting new calibration parameters or thresholds after inspecting test results compromises the independence of the test set. See [validation and error analysis](validation_analysis.md) for the additional inputs needed to review errors, plot calibration curves, analyze subgroups, and compare results with CheXpert.
