# CXR-CAD inference API and dashboard

[Project home](../README.md) · [Data and labels](../docs/data_description.md) · [Grad-CAM and error analysis](../docs/validation_analysis.md)

Upload a frontal chest X-ray to see probabilities for 14 findings, a list of findings that meet their thresholds, and a Grad-CAM overlay for the highest score. The repository includes the final weights and calibration coefficients, so the full training dataset is optional for inference.

> **For research and education only.** Do not use this system for clinical diagnosis or treatment decisions. Use only de-identified images you have permission to process.

## Start with Docker

Run all commands from the **repository root**. Start Docker, then use Compose to launch FastAPI and Streamlit together.

```bash
docker compose -f serving/compose.yaml up --build
```

The first build can take several minutes while PyTorch installs. The [API image](Dockerfile) contains both sets of weights, calibration coefficients, and thresholds. The [dashboard image](Dockerfile.dashboard) calls the API and displays its response.

1. Check that the [health endpoint](http://localhost:8000/health) returns `model_loaded` as `true`.
2. Open the [dashboard](http://localhost:8501) and select a PNG or JPEG. Refresh the page if you opened it before the API was ready.
3. To submit requests directly, use the [interactive API docs](http://localhost:8000/docs).

Press `Ctrl+C` to stop the services, then remove the containers.

```bash
docker compose -f serving/compose.yaml down
```

## Run locally

The examples use a macOS or Linux shell. Activate the same Python 3.11 or later virtual environment in both terminals.

**Terminal 1** installs the API and dashboard dependencies and starts the API with the bundled weights.

```bash
python -m pip install -r serving/requirements.txt -r serving/requirements-model.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install -r serving/requirements-dashboard.txt
MODEL_BACKEND=frozen MODEL_VERSION=v1.0.0 \
  python -m uvicorn app.main:app --app-dir serving --port 8000
```

**Terminal 2** checks the API and starts the dashboard.

```bash
curl -sS http://localhost:8000/health
python -m streamlit run serving/dashboard/app.py --server.port 8501
```

**Set `MODEL_BACKEND=frozen` for local inference.** The default local backend, `dummy`, generates simulated scores from an image hash and can also report a healthy status. The `model_version` field displays a configured string. Check the backend setting in the launch command to confirm which implementation is running.

## API requests and responses

`GET /health` returns the server status (`status`), model availability (`model_loaded`), version label (`model_version`), and UTC time (`timestamp`).

`POST /predict` accepts one PNG or JPEG in the `file` field of a `multipart/form-data` request. The default limit is 10 MiB. Replace `sample.png` with your file path. For a JPEG, use `type=image/jpeg`.

```bash
curl -sS -F "file=@sample.png;type=image/png" http://localhost:8000/predict
```

| Response field | Meaning |
|---|---|
| `predictions` | One probability per finding. Multiple findings can coexist, so the 14 probabilities need not sum to one. |
| `detected_diseases` | Findings whose returned probabilities meet or exceed their individual thresholds. The list can be empty. |
| `top1_disease`, `top1_probability` | The highest-scoring finding and its probability, regardless of the threshold. |
| `gradcam_heatmap` | A PNG overlay for the highest-scoring finding, encoded as a `data:image/png;base64,...` URI. |
| `gradcam_activation` | Optional normalized Grad-CAM grid for the same finding. Request it with `POST /predict?include_cam=true`. |
| `inference_time_ms` | Server time for decoding, inference, heatmap generation, and threshold checks after reading the file. Excludes upload and response transfer. |

| HTTP status | What to check |
|---|---|
| 400 | Verify the PNG or JPEG file is intact and within the image decoder’s pixel limit. |
| 413 | Reduce the file size to fit the upload limit. |
| 415 | Set the file's Content-Type to `image/png` or `image/jpeg`. |
| 422 | Include the required `file` field. |
| 503 | Check the health response and API startup logs for model loading errors. |

[API routes](app/main.py) · [Response schemas](app/schemas.py) · [Image validation](app/image_utils.py)

## Reading the dashboard

Upload a de-identified frontal chest X-ray (PA or AP) in PNG or JPEG format.

![Upload screen for a single chest X-ray](docs/dashboard_overview.png)

- **Image viewer** — **AI Overlay** opens by default. Select **Original** to hide the contours, then **AI Overlay** to restore them without rerunning inference. If the activation grid is missing or flat, the viewer shows **Original** and disables **AI Overlay**.
- **Dashed lines** — Amber and red trace 40% and 70% of peak Grad-CAM activation for the highest-scoring finding. The dashboard interpolates and lightly smooths the grid for display. These levels do not indicate disease probability, severity, or lesion boundaries.
- **Detected findings** — Each finding must meet its [own threshold](../reports/operating_points/thresholds_oof.csv). The highest-scoring finding can fall below its threshold even when another finding qualifies.
- **All findings** — Review all 14 probabilities from highest to lowest. The [frozen ensemble](../src/cxr_cad/inference/ensemble.py) converts the image to grayscale, resizes it to 224 × 224 pixels, and averages the calibrated probabilities from DenseNet-121 and EfficientNet-B0.

Use **Print results** to open the print dialog or **Download results** to save a JSON file without the images.

The example below uses a **synthetic grayscale test pattern** and the bundled weights. It contains no patient image or identifier. The scores have no clinical meaning.

![Dashboard results for a synthetic test pattern alongside the model scores](docs/dashboard_results.png)

## Configuration

Compare the [Compose settings](compose.yaml) with the [local defaults](app/config.py). See the [environment variable example](.env.example) for available options. Set variables directly in your shell when launching Python locally.

| Variable | Compose default | Local default and behavior |
|---|---|---|
| `MODEL_BACKEND` | `frozen` | Defaults to `dummy` locally. `frozen` loads the bundled weights. `ensemble` expects a separate export. |
| `MODEL_VERSION` | `v1.0.0` | Defaults to `v0.0.1-dummy` locally. The health endpoint displays this value. |
| `DEVICE` | `auto` | Same locally. Selects a GPU if CUDA is available and the CPU otherwise. |
| `THRESHOLD_CRITERION` | `YoudenJ` | Same locally. `Sensitivity90` and `Specificity90` target 90% on out-of-fold predictions. |
| `GRADCAM_IMPL` | `fast` | Same locally. The frozen backend supports `fast` and `official`. |
| `HEATMAP_MAX_SIDE` | `512` | Same locally. Limits the longer side of the frozen backend's overlay in pixels. |
| `USE_TTA` | `false` | Same locally. Only `ensemble` can average predictions over the original and horizontally flipped views. |
| `API_URL` | `http://api:8000` | The local dashboard defaults to `http://localhost:8000`. |

Compose does not currently pass `MAX_UPLOAD_MB` (default 10), `DETECT_THRESHOLD` (default 0.5, dummy only), or `TORCH_THREADS` (default 0) to the API container. To override them in Docker, add them to `api.environment` in [compose.yaml](compose.yaml).

- To use **another checkout**, set `AICORE_DIR` to its absolute root path before starting the API. It must contain `src/cxr_cad/`, `reports/`, and `checkpoints/`.
- For **exported models**, set `ARTIFACT_DIR` to a directory containing `<model>/final_model.pth` and `calibration/<model>/calibration_parameters.json` for each model, plus a shared `thresholds_oof.csv`. The default Docker image omits this layout. See the [backend implementation](app/model_service.py).

## Tests

Install the model, [dashboard](requirements-dashboard.txt), and [development dependencies](requirements-dev.txt), then run the service tests from the repository root.

```bash
python -m pip install -r serving/requirements-model.txt -r serving/requirements-dev.txt \
  -r serving/requirements-dashboard.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu
python -m pytest tests/serving -v
```

[Dashboard tests](../tests/serving/test_dashboard.py) use a mock API to check uploads, error handling, and the results view. [API tests](../tests/serving/test_api.py) cover file type and size, response structure, and threshold boundaries. [Calibration tests](../tests/serving/test_calibration.py) check the Platt formula and threshold files. [Frozen model tests](../tests/serving/test_frozen_model.py) require the two Grad-CAM implementations to differ by less than 0.0001 in probability and at most 3 in pixel value. These tests may skip if PyTorch or the DenseNet weights are unavailable.

### Latency

In a previous CPU benchmark on Docker Desktop with WSL2, 25 requests using a 1024 × 1024 PNG averaged about 190 ms end to end, including upload. Times ranged from 172 to 251 ms for `fast` and 657 to 950 ms for `official`. The team did not measure GPU latency.

`official` runs DenseNet again to compute gradients. `fast` reuses the final block's features. Both paths use the [shared Grad-CAM module](../src/cxr_cad/inference/grad_cam.py) to normalize and blend the heatmap.
