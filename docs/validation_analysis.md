# Error analysis and model validation

[Project home](../README.md) · [Experiment report](experiment_report.md) · [Analysis inputs](data_description.md#analysis-inputs) · [Serving guide](../serving/README.md)

We analyzed errors, subgroup performance, and probability calibration on **25,596 images from the official NIH test set**. We averaged the per-disease Platt-calibrated probabilities from DenseNet-121 and EfficientNet-B0. We used neither horizontal flips nor contrast-limited adaptive histogram equalization (CLAHE).

| Question | Result |
|---|---|
| [Did repeat inference change any decisions?](#error-cases-and-repeat-inference) | All 28 selected decisions matched. The largest absolute probability difference was 0.4078. |
| [Which finding showed the largest subgroup gap?](#subgroup-performance) | Only Hernia showed an AUROC gap of at least 0.10 across age groups. The youngest group had just one positive image. |
| [Can the calibration results be verified?](#calibration-check) | We verified 42 calibration errors from the saved bin statistics. Regenerating the plots requires the full prediction table. |
| [Does performance hold on external data?](#chexpert-external-validation) | We checked the CheXpert evaluation procedure with synthetic inputs. Performance on real external data remains unmeasured. |

Run the commands below from the repository root after setting up the [training environment](reproduction_guide.md#training-environment). The aggregate results are available without installing any packages. Keep images, identifiers, per-image scores, and overlays in local storage.

## Error cases and repeat inference

We classified scores at or above the [Youden J thresholds selected from out-of-fold predictions](experiment_report.md#thresholds-and-operating-points) as positive. For each of the 14 diseases, we selected the highest-scoring false positive (FP) and the lowest-scoring false negative (FN). These extreme cases cannot establish how often each error pattern occurs.

[Error counts by disease](../reports/validation/error_counts.csv) summarize the original evaluation. The public release excludes individual case records.

We repeated inference on the CPU using 224 × 224 PNGs from a public NIH mirror. Decisions matched for all 28 selected findings. The median absolute difference between saved and recomputed probabilities was 0.0283, and the maximum was 0.4078. We could not verify whether the image pixels and inference environment matched those of the original run.

### Observations from 5 false positives and 6 false negatives

In false positives, activation often covered broad regions near the lung bases, diaphragm, or cardiac silhouette. Image-level labels cannot establish whether activation overlaps a lesion. Several false negatives showed strong activation outside the lungs, including the upper abdomen, shoulder, and chest wall. Comparing scores before and after masking those regions could help assess their influence. Automatically extracted labels can also contain errors.

Each heatmap is normalized separately, so color intensity cannot be used to compare probabilities across images.

### Rerun the case review

First [generate the subgroup and error tables](#subgroup-performance) using local test predictions and metadata. The command below reads the resulting case table and uses the corresponding images from the [local NIH image directory](data_description.md#local-data-layout).

```bash
python -m cxr_cad.evaluation.render_error_cases \
  --cases build/validation/error_cases.csv --image-dir data/images-224 \
  --output build/validation/cam_review --device cpu
```

The command writes individual PNG overlays, comparison sheets (`FP_review.jpg` and `FN_review.jpg`), and recomputed scores (`replay.csv`) to `build/validation/cam_review/`. Keep these outputs private.

### Grad-CAM and the API

The [inference module](../src/cxr_cad/inference/ensemble.py) returns ensemble probabilities. [Grad-CAM](../src/cxr_cad/inference/grad_cam.py) uses the last convolutional layer of DenseNet-121. You can request a specific disease to inspect a false negative even when a different disease has the highest score. For this example, save an authorized, de-identified image as `data/example.png`.

```python
from PIL import Image
from cxr_cad.inference.ensemble import FrozenEnsemble

engine = FrozenEnsemble(device="cpu")
with Image.open("data/example.png") as image:
    top = engine.explain(image)
    target = engine.explain(image, disease="Atelectasis")
    positives = engine.explain_positives(image, criterion="YoudenJ")
```

- `explain` returns `disease`, `probability`, `cam_model`, `mime_type`, and `overlay_base64`. `explain_positives` includes only scores **strictly above** the corresponding thresholds.
- The [FastAPI prediction endpoint](../serving/README.md#api-requests-and-responses) returns the PNG overlay for the highest-scoring finding as a data URI in `gradcam_heatmap`. Its detection list includes rounded probabilities equal to the threshold.

## Subgroup performance

The 25,596 rows joined with metadata had unique image IDs and covered the same images as the original test predictions. Patient IDs and all 14 labels matched exactly. Ensemble probabilities agreed within an absolute tolerance of 0.000001. Restricting age to 0–120 years excluded 4 images from the age comparison.

| Variable | Group | Images | Patients | Mean AUROC across 14 diseases |
|---|---|---:|---:|---:|
| Gender | Female | 10,714 | 1,240 | 0.8078 |
| Gender | Male | 14,882 | 1,557 | 0.8078 |
| Projection | PA | 11,096 | 2,647 | 0.8024 |
| Projection | AP | 14,500 | 1,188 | 0.7843 |
| Age | 0–39 years | 8,290 | 1,048 | 0.7694 |
| Age | 40–59 years | 11,224 | 1,169 | 0.8079 |
| Age | 60 years and older | 6,078 | 686 | 0.7952 |

A patient can appear in multiple age or projection groups. For **Hernia**, the rank of a single positive image determined the AUROC of 0.3109 in the 0–39 group. The 40–59 group had 29 positives and an AUROC of 0.9467. The group aged 60 and older had 56 positives and an AUROC of 0.9048. These comparisons cannot isolate the effect of age.

[Subgroup summary](../reports/validation/subgroups.csv) · [Positive and negative counts and AUROC by disease](../reports/validation/subgroup_diseases.csv) · [Subgroup gaps](../reports/validation/subgroup_gaps.csv)

Run the [NIH test evaluation](reproduction_guide.md#nih-test-evaluation) with both models. Prepare a [local copy joined with metadata](data_description.md#analysis-inputs) and use the original prediction file as the reference. This produces three subgroup tables, error counts, and the local case table.

```bash
python -m cxr_cad.evaluation.analyze_subgroups \
  --csv data/test_predictions_with_metadata.csv \
  --reference reports/test_evaluation/test_predictions.csv --output build/validation
```

## Calibration check

The [reliability diagrams](../reports/validation/reliability.png) compare mean predicted probability with the observed positive rate in each bin. The [bin statistics](../reports/validation/reliability_bins.csv) contain 630 rows covering 14 diseases × 3 methods (raw, temperature scaling, and Platt scaling) × 15 bins. We recomputed expected calibration error (ECE) by weighting each bin's absolute gap by its share of images and summing across bins. Across all 42 ECE values, the largest absolute difference from the [published metrics](../reports/test_evaluation/test_per_disease_metrics.csv) was below 3.2 × 10⁻¹².

Regenerating the plots requires ensemble probabilities for all three methods. Run the [NIH test evaluation](reproduction_guide.md#nih-test-evaluation) with both models and pass the full prediction table to the plotting command.

```bash
python -m cxr_cad.evaluation.plot_reliability \
  --csv reports/test_evaluation/test_predictions.csv --output build/validation
```

## CheXpert external validation

**The NIH internal reference for the five shared findings is 0.8122 AUROC and 0.2956 average precision.** The repository does not include CheXpert images or reference labels. Synthetic inputs were used to test frontal image selection, uncertain label exclusion, checkpoint inference, and averaging across comparable findings.

1. Obtain the official CheXpert v1.0-small validation data from [Stanford](https://aimi.stanford.edu/datasets/chexpert-chest-x-rays). Each `Path` in `valid.csv` must resolve to an image under `--image-root`. Missing or duplicate paths cause an error.
2. Use frontal images only and keep the NIH models and calibration parameters fixed. The shared findings are Atelectasis, Cardiomegaly, Consolidation, Edema, and Effusion. NIH Effusion maps to CheXpert Pleural Effusion.
3. Evaluate only labels 0 and 1, excluding uncertain (−1) and missing values separately for each finding. Give equal weight to findings with both positive and negative examples in both cohorts.

```bash
python -m cxr_cad.evaluation.evaluate_chexpert \
  --csv data/external/CheXpert-v1.0-small/valid.csv \
  --image-root data/external --output build/chexpert
```

The [evaluation script](../src/cxr_cad/evaluation/evaluate_chexpert.py) writes per-finding results to `chexpert_diseases.csv` and averages to `chexpert_macro.csv` under `build/chexpert/`. Each difference is **the external value minus the internal value**. Review the following comparisons in the accompanying `domain_shift.md`.

| Factor | What to check |
|---|---|
| Projection | Mean AUROC differed by 0.0181 between PA and AP images on NIH. Compare image counts and performance by projection in the external cohort. Isolating equipment effects requires device information. |
| Sample composition | Compare changes in average precision alongside prevalence and positive counts for each finding. |
| Label definitions | Compare NIH's automated extraction with [CheXpert labeling criteria](https://stanfordmlgroup.github.io/competitions/chexpert/). Review exclusions per finding and the scope of the Effusion mapping. |
