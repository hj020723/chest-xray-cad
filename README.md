# CXR-CAD · Multi-label chest X-ray classification

[![CXR-CAD dashboard showing Grad-CAM contours for cardiomegaly](serving/docs/dashboard_thumbnail.png)](serving/README.md#reading-the-dashboard)

*Selected [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC) example. The dashed lines show relative Grad-CAM activation. They do not mark verified lesion boundaries.*

CXR-CAD estimates the probability of 14 findings on a frontal chest radiograph. It calibrates the DenseNet-121 and EfficientNet-B0 predictions separately for each finding, averages their probabilities, and generates a Grad-CAM overlay for the highest-scoring finding.

> **For research and education only.** Do not use this prototype for clinical diagnosis, triage, or treatment decisions. The reported results come from internal evaluation on NIH ChestX-ray14. Performance on real CheXpert images remains unmeasured.

The public release includes trained weights, aggregate results, the NIH dashboard preview above, and a synthetic example. Source radiographs, per-image split manifests, prediction tables, and case-level reports stay local. [Data preparation](docs/data_description.md) explains how to regenerate these files from an authorized dataset.

## Getting started

| Goal | Guide | What you need |
|---|---|---|
| Review performance and experimental choices | [Experiment report](docs/experiment_report.md) · [Test summary](reports/test_evaluation/test_summary.csv) | Included reports |
| Analyze one image | [API and dashboard](serving/README.md) | Docker Compose and a PNG or JPEG |
| Recalculate metrics | [Saved predictions](docs/reproduction_guide.md#recalculate-metrics-from-saved-predictions) | Local out-of-fold and test predictions, plus Python |
| Train and evaluate models | [Data preparation](docs/data_description.md) · [Reproduction guide](docs/reproduction_guide.md) | NIH images, metadata, and official split lists |
| Examine errors, subgroups, and external validation | [Validation analysis](docs/validation_analysis.md) | Included tables for review. Each analysis lists its own inputs for reruns. |
| Update an older script or notebook | [File and module changes](docs/file_renames.md) | Previous command or import path |

## Quick start

### Run the dashboard

Run this command from the repository root. The repository includes both trained models, calibration coefficients, and decision thresholds. You can start the dashboard without the training data.

```bash
docker compose -f serving/compose.yaml up --build
```

Once the [health endpoint](http://localhost:8000/health) returns `model_loaded` as `true`, open the [dashboard](http://localhost:8501) and upload an image. You can also submit requests through the [interactive API docs](http://localhost:8000/docs). To stop the services, press `Ctrl+C` and run `docker compose -f serving/compose.yaml down`.

Switch between **Original**, **Contours**, and **Heatmap** to compare the image with the Grad-CAM views for the highest-scoring finding. **Detected findings** lists every finding that meets its own threshold, which can exclude the highest-scoring finding.

[Upload screen](serving/docs/dashboard_overview.png) · [Example results](serving/docs/dashboard_results.png) · [Reading the dashboard](serving/README.md#reading-the-dashboard)

### Evaluate saved predictions

First generate or supply the local OOF and test prediction files described in the [reproduction guide](docs/reproduction_guide.md). [Set up the analysis environment](docs/reproduction_guide.md#recalculate-metrics-from-saved-predictions), then run both commands in order. They write to `build/` and leave the published files in `reports/` intact.

```bash
python -m cxr_cad.evaluation.select_operating_points --output-dir build/operating_points
python -m cxr_cad.evaluation.analyze_disease_metrics --operating-points build/operating_points/test_operating_points.csv --output-dir build/disease_metrics
```

The first command selects thresholds from validation predictions and applies them to the test set. The second joins the resulting operating points with ranking metrics for each finding. Compare the three model configurations in `build/disease_metrics/test_disease_ranking_summary.csv`.

## NIH test results

The official test split contains **25,596 images** from a dataset of 112,120 images and 30,805 patients. These results use Platt calibration without horizontal flips. Each finding has equal weight. The project reports average precision (AP) under the name AUPRC. Lower expected calibration error (ECE) indicates better calibration.

| Model | AUROC | Average precision | Mean ECE across findings |
|---|---:|---:|---:|
| DenseNet-121 | 0.8044 | 0.2699 | 0.0120 |
| EfficientNet-B0 | 0.7878 | 0.2448 | 0.0119 |
| **Ensemble mean** | **0.8083** | **0.2744** | **0.0120** |

[All configurations](reports/test_evaluation/test_summary.csv) · [Metrics by finding](reports/test_evaluation/test_per_disease_metrics.csv) · [Calibration curves](reports/validation/reliability.png)

### How thresholds affect performance

We grouped the 86,524 training and validation images into five folds by patient. Each model trained on four folds and predicted the held-out fold. Combining the five sets of held-out predictions gave us **out-of-fold (OOF) predictions**. We selected a threshold for each finding on these predictions and applied it to the official test set.

| Ensemble selection criterion | Sensitivity | Specificity | Positive predictive value | Negative predictive value | F1 |
|---|---:|---:|---:|---:|---:|
| Maximum Youden J | 0.8316 | 0.6206 | 0.1442 | 0.9757 | 0.2340 |
| OOF sensitivity ≥ 90% | 0.9442 | 0.3856 | 0.1084 | 0.9857 | 0.1863 |
| OOF specificity ≥ 90% | 0.6309 | 0.8141 | 0.1944 | 0.9617 | 0.2774 |

The **90% target applies during threshold selection**. For example, the thresholds selected for 90% OOF specificity achieved 81.41% mean specificity on the test set. See [operating points](reports/operating_points/test_operating_points.csv) and [error analysis](docs/validation_analysis.md#error-cases-and-repeat-inference) for sample counts and aggregate error patterns.

## Repository layout

| Area | Implementation and configuration | Related files |
|---|---|---|
| Data checks and splits | [Data package](src/cxr_cad/data/) · [Local manifest cleanup](scripts/sanitize_public_splits.py) | [Split summary](splits/split_metadata.json) · [Patient overlap checks](reports/groupkfold/fold_integrity_report.csv) |
| Models and training | [Models](src/cxr_cad/models/) · [Training](src/cxr_cad/training/) · [Training settings](configs/training.json) | [Cross-validation](reports/cross_validation/) · [Final weights](checkpoints/final/) |
| Calibration and evaluation | [Calibration](src/cxr_cad/calibration/) · [Evaluation](src/cxr_cad/evaluation/) | [OOF workflow](docs/reproduction_guide.md#oof-extraction-and-calibration) · [Coefficients](reports/calibration/) · [Thresholds](reports/operating_points/thresholds_oof.csv) |
| Inference and serving | [Inference](src/cxr_cad/inference/) · [FastAPI](serving/app/) · [Streamlit](serving/dashboard/) | [Compose configuration](serving/compose.yaml) · [Service tests](tests/serving/) |
| Shared settings | [Label order and normalization](src/cxr_cad/constants.py) · [Repository paths](src/cxr_cad/paths.py) | [Package and tooling](pyproject.toml) · [Dependencies](requirements.txt) |

### Development and testing

Set up the [training environment](docs/reproduction_guide.md#training-environment) and run these commands from the repository root. The tests cover data splits, training loops, evaluation metrics, API responses, and inference with the bundled weights. They run without the original NIH images.

```bash
python -m pip install -r serving/requirements-dev.txt ruff
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

Use `snake_case` for functions and variables, `PascalCase` for classes, and `UPPER_SNAKE_CASE` for module constants. Prefix private helpers with `_`. Distinguish `logits` from `probabilities` and a label name (`disease`) from its position (`disease_index`). [Ruff settings](pyproject.toml) enforce naming conventions and flag names that shadow Python built-ins.

[Data tests](tests/test_data.py) · [Training tests](tests/test_training.py) · [OOF and calibration tests](tests/test_oof_calibration.py) · [Evaluation tests](tests/test_evaluation.py) · [Repository checks](tests/test_project_layout.py)

## Data sources and citation

[NIH Clinical Center](https://nihcc.app.box.com/v/ChestXray-NIHCC) · [Resized 224 × 224 PNGs](https://www.kaggle.com/datasets/khanfashee/nih-chest-x-ray-14-224x224-resized) · [Data layout and sharing guidance](docs/data_description.md)

Wang, X., Peng, Y., Lu, L., Lu, Z., Bagheri, M., & Summers, R. M. (2017). [ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases](https://doi.org/10.1109/CVPR.2017.369). *IEEE Conference on Computer Vision and Pattern Recognition*, 3462–3471. The dataset introduced in this paper was later extended to ChestX-ray14.
