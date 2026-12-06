# File and module changes

[Project home](../README.md) · [Reproduction guide](reproduction_guide.md) · [Run the service](../serving/README.md)

When updating an older command or notebook, check both the package path and the filename. All paths below are relative to the repository root. Model weights, split manifests, and published reports retain their original names.

## Command-line modules

[Set up the environment](reproduction_guide.md#training-environment) before running these commands. **The first three commands immediately update reports or split files.** Review the [inputs and files they overwrite](reproduction_guide.md#data-checks-and-splits) first. The last four commands display help. Replace `--help` with the options for your run.

| Previous name | Command from the repository root | Source |
|---|---|---|
| `quality_check.py` | `python -m cxr_cad.data.check_quality` | [check_quality.py](../src/cxr_cad/data/check_quality.py) |
| `brightness_check.py` | `python -m cxr_cad.data.check_brightness` | [check_brightness.py](../src/cxr_cad/data/check_brightness.py) |
| `prepare_data.py` | `python -m cxr_cad.data.prepare_splits` | [prepare_splits.py](../src/cxr_cad/data/prepare_splits.py) |
| `train.py` | `python -m cxr_cad.training.train_cv --help` | [train_cv.py](../src/cxr_cad/training/train_cv.py) |
| `evaluate_test.py` | `python -m cxr_cad.evaluation.evaluate_nih --help` | [evaluate_nih.py](../src/cxr_cad/evaluation/evaluate_nih.py) |
| `operating_points.py` | `python -m cxr_cad.evaluation.select_operating_points --help` | [select_operating_points.py](../src/cxr_cad/evaluation/select_operating_points.py) |
| `analyze_test_groups.py` | `python -m cxr_cad.evaluation.analyze_subgroups --help` | [analyze_subgroups.py](../src/cxr_cad/evaluation/analyze_subgroups.py) |

## Configuration and shared code

| Directory | Previous name | Current name |
|---|---|---|
| `configs/` | `train_config.json` | [training.json](../configs/training.json) |
| `src/cxr_cad/training/` | `manifests.py` | [split_validation.py](../src/cxr_cad/training/split_validation.py) |
| `src/cxr_cad/inference/` | `gradcam.py` | [grad_cam.py](../src/cxr_cad/inference/grad_cam.py) |

If an older import references `manifests`, check which functions it uses. The [data manifest module](../src/cxr_cad/data/manifests.py) defines paths and column names. The [training split validator](../src/cxr_cad/training/split_validation.py) checks for patient overlap.

## Services and tests

| Directory | Previous name | Current name |
|---|---|---|
| `serving/app/` | `utils.py` | [image_utils.py](../serving/app/image_utils.py) |
| `serving/` | `docker-compose.yml` | [compose.yaml](../serving/compose.yaml) |
| `serving/docs/` | `dashboard_top.png` | [dashboard_overview.png](../serving/docs/dashboard_overview.png) |
| `serving/docs/` | `dashboard_result.png` | [dashboard_results.png](../serving/docs/dashboard_results.png) |
| `tests/serving/` | `test_frozen_smoke.py` | [test_frozen_model.py](../tests/serving/test_frozen_model.py) |
| `tests/` | `test_package.py` | [test_project_layout.py](../tests/test_project_layout.py) |

Run `docker compose -f serving/compose.yaml up --build` from the repository root or `docker compose up --build` from `serving/`.

## Legacy import and test paths

Older versions placed Python files directly under `src/`. Use the corresponding modules in the [current package](../src/cxr_cad/) for imports.

| Previous path | Current location | Example |
|---|---|---|
| `src/models.py` | [Model definitions](../src/cxr_cad/models/backbones.py) | `from cxr_cad.models.backbones import build_model` |
| `src/cxr_inference.py` | [Frozen ensemble](../src/cxr_cad/inference/ensemble.py) | `from cxr_cad.inference.ensemble import FrozenEnsemble` |
| `serving/tests/` | [Service tests](../tests/serving/) | `python -m pytest tests/serving -v` |
| `serving/pytest.ini` | [Project settings](../pyproject.toml) | From the repository root, run `python -m pytest -q` |
