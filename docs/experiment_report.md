# CXR-CAD experiment report

[Project home](../README.md) · [Data reference](data_description.md) · [Reproduction guide](reproduction_guide.md) · [Error and subgroup analysis](validation_analysis.md)

The ensemble predicts 14 findings on frontal NIH ChestX-ray14 images by averaging the Platt-calibrated probabilities from DenseNet-121 and EfficientNet-B0 for each disease. On 25,596 official test images without horizontal flips, the ensemble achieved **0.808302 AUROC**, **0.274402 average precision (AP)**, and **0.011981 expected calibration error (ECE)**, averaged across the 14 diseases.

- **Training.** In five-fold cross-validation grouped by patient, DenseNet-121 performed best on all three metrics with `gamma=0` and contrast-limited adaptive histogram equalization (CLAHE) disabled.
- **Calibration.** Platt scaling reduced the ensemble’s mean per-disease ECE from 0.312575 to 0.011981.
- **Thresholds.** We selected thresholds from out-of-fold (OOF) predictions on the training and validation set. Targeting 90% specificity on OOF predictions yielded 81.41% mean specificity for the ensemble on the test set.

> For education and research only. Performance on real CheXpert images remains unmeasured. Do not use these results or thresholds for clinical diagnosis or patient triage.

## Data and patient splits

We kept the [official NIH split](../splits/split_metadata.json). Each image can have multiple findings. For `No Finding`, all 14 labels are zero. The [results by disease](#results-by-disease) follow the [model output order](../src/cxr_cad/constants.py).

| Split | Images | Patients |
|---|---:|---:|
| Training and validation | 86,524 | 28,008 |
| Test | 25,596 | 2,797 |
| **Total** | **112,120** | **30,805** |

The [split generator](../src/cxr_cad/data/prepare_splits.py) applies `GroupKFold(n_splits=5)` to the official training and validation list, grouping by `Patient ID`. Each manifest contains `Image Index`, `Patient ID`, and 14 binary disease labels. This release includes aggregate results and model parameters. [Generate the manifests locally](reproduction_guide.md#data-checks-and-splits) using the official split lists and metadata.

| Fold | Training images | Validation images | Training patients | Validation patients |
|---|---:|---:|---:|---:|
| 1 | 69,219 | 17,305 | 22,407 | 5,601 |
| 2 | 69,219 | 17,305 | 22,406 | 5,602 |
| 3 | 69,219 | 17,305 | 22,406 | 5,602 |
| 4 | 69,219 | 17,305 | 22,406 | 5,602 |
| 5 | 69,220 | 17,304 | 22,407 | 5,601 |

The [fold integrity checks](../reports/groupkfold/fold_integrity_report.csv) confirmed that the training and validation partitions in every fold together covered the full official training and validation set. Each image and patient appeared in validation exactly once. No patient appeared in both partitions of a fold or in both the development and test sets.

### Image quality and brightness

The [quality report](../reports/data_quality/data_quality_report.txt) records 112,120 metadata rows and 112,120 images, with zero errors or warnings. All images in the original experiment were 224 × 224 PNGs. Of these, 111,601 were grayscale (`L`) and 519 were grayscale with a fully opaque alpha channel (`LA`).

The two brightness checks used different populations and selection rules.

| Check | Population and selection rule | Images flagged |
|---|---|---|
| Original experiment | All images with mean intensity below 50 or above 195 | 75 below and 51 above, for a total of 126 |
| [Current brightness check](../src/cxr_cad/data/check_brightness.py) | On the training and validation set, exclude intensities 0–5 when computing mean intensity. Combine the 30 lowest and 30 highest means with the 30 largest fractions of pixels at intensity 250 or above. Remove duplicates. | 81 distinct images |

Of the 126 images flagged in the original experiment, 83 came from patients under 18, 39 from adults, and 4 from patients of unknown age. We retained all images because filtering by brightness alone could disproportionately exclude pediatric images or remove valid variation in acquisition conditions.

## Training methods

The [dataset loader](../src/cxr_cad/data/dataset.py) reads each PNG in grayscale, converts it to three-channel RGB, and scales the pixels to a tensor in the range 0–1. It then normalizes each channel using the ImageNet means `(0.485, 0.456, 0.406)` and standard deviations `(0.229, 0.224, 0.225)`.

[Both models](../src/cxr_cad/models/backbones.py) started with torchvision weights pretrained on ImageNet. We replaced the original 1,000-class classifier with a linear layer that outputs 14 logits, one per disease. A sigmoid converts each logit to a probability.

### Loss and training settings

The [multilabel focal loss](../src/cxr_cad/training/losses.py) multiplies positive-weighted BCEWithLogits loss by `(1 − pₜ)^γ`. For logit `z` and target `y`, `p = sigmoid(z)` and `pₜ = y × p + (1 − y) × (1 − p)`. At `γ = 0`, this reduces to weighted BCEWithLogits loss.

For each disease, `pos_weight` is the number of negatives divided by the number of positives. We computed it on the training partition of each fold during cross-validation and [recomputed it on the full training and validation set](../reports/training_final/densenet121/final_off/pos_weight_trainval.csv) for final training.

| Setting | Value |
|---|---|
| Base seed | 42, plus the fold number during cross-validation |
| Maximum epochs per fold | 30 |
| Early stopping | Stop after 5 consecutive epochs without improvement in validation AUROC |
| Batch size / data loader workers | 32 / 4 |
| Backbone / classifier learning rate | 1e-4 / 5e-4 |
| Optimizer / weight decay | AdamW / 1e-4 |
| Learning rate scheduler | CosineAnnealingLR |
| Mixed precision | Enabled on CUDA |
| CLAHE / data augmentation in final training | Both disabled |
| ECE bins | 15 |

[Default configuration](../configs/training.json) · [Cross-validation](../src/cxr_cad/training/train_cv.py) · [Shared training loop](../src/cxr_cad/training/engine.py)

## Cross-validation and final training

The next three tables report the **mean ± standard deviation across five folds**. Higher AUROC and average precision (AP) indicate better ranking. Lower ECE indicates closer agreement between predicted probabilities and observed positive rates. The project reports AP as AUPRC.

### Focal loss gamma

We compared [three gamma values](../reports/cross_validation/gamma_comparison.csv) for DenseNet-121 with CLAHE disabled. Gamma 0 produced the highest AUROC and AP and the lowest ECE.

| Gamma | AUROC | AP | ECE |
|---:|---:|---:|---:|
| **0** | **0.819253 ± 0.006935** | **0.219918 ± 0.012519** | **0.234622 ± 0.015771** |
| 1 | 0.816698 ± 0.007147 | 0.218925 ± 0.009345 | 0.278542 ± 0.023905 |
| 2 | 0.815492 ± 0.006340 | 0.214639 ± 0.011525 | 0.322932 ± 0.025814 |

### Local contrast enhancement

We [compared training with and without CLAHE](../reports/cross_validation/clahe_comparison.csv) for DenseNet-121 at gamma 0. We used `clipLimit=2.0` and `tileGridSize=(8, 8)`, then [saved the enhanced images separately](../src/cxr_cad/data/precompute_clahe.py) to preserve the originals and avoid applying CLAHE twice. Disabling CLAHE improved all three metrics.

| Metric | Without CLAHE | With CLAHE |
|---|---:|---:|
| AUROC | **0.819253 ± 0.006935** | 0.815676 ± 0.006396 |
| AP | **0.219918 ± 0.012519** | 0.209754 ± 0.011844 |
| ECE | **0.234622 ± 0.015771** | 0.257407 ± 0.040358 |

### Model comparison

In the [cross-validation comparison](../reports/cross_validation/model_comparison.csv) at gamma 0 with CLAHE disabled, DenseNet-121 led on all three mean metrics. We trained both models on the full training and validation set to measure the effect of averaging their probabilities.

| Model | AUROC | AP | ECE | Mean best epoch |
|---|---:|---:|---:|---:|
| **DenseNet-121** | **0.819253 ± 0.006935** | **0.219918 ± 0.012519** | **0.234622 ± 0.015771** | 5.0 |
| EfficientNet-B0 | 0.807096 ± 0.004610 | 0.196219 ± 0.008090 | 0.256237 ± 0.012624 | 3.8 |

### Final epoch count

Each fold used about 80% of the training and validation images for training. To account for this, we multiplied the mean best epoch by 0.8, rounded to the nearest integer, and enforced a minimum of 1 epoch. [Final training](../src/cxr_cad/training/train_final.py) used all 86,524 training and validation images without a separate validation pass or early stopping. The test list served only to check for patient overlap.

| Model | Mean best epoch across folds | Final epochs | Saved weights |
|---|---:|---:|---|
| [DenseNet-121](../reports/cross_validation/densenet121_fold_metrics.csv) | 5.0 | 4 | [Final weights](../checkpoints/final/densenet121/gamma_0/final_off/final_model.pth) |
| [EfficientNet-B0](../reports/cross_validation/efficientnet_b0_fold_metrics.csv) | 3.8 | 3 | [Final weights](../checkpoints/final/efficientnet_b0/gamma_0/final_off/final_model.pth) |

## Calibration and ensembling

The [OOF extractor](../src/cxr_cad/calibration/extract_oof.py) predicts each image with the fold model that excluded that patient from training. The original DenseNet-121 and EfficientNet-B0 prediction tables each covered 86,524 images from 28,008 patients. Image IDs, patient IDs, fold numbers, and labels matched across both tables. Each table also matched the combined predictions from its five folds. To [regenerate the OOF tables locally](reproduction_guide.md#oof-extraction-and-calibration), train both models on each fold and retain the ten fold checkpoints.

The [calibration module](../src/cxr_cad/calibration/fit_calibrators.py) fits two transformations to OOF logits.

- **Temperature scaling** estimates one positive temperature `T` per model and computes `sigmoid(z / T)`.
- **Platt scaling** estimates a slope `a` and intercept `b` for each disease in each model and computes `sigmoid(a × z + b)`.

| Model and calibration parameters | Temperature T | Uncalibrated NLL | Temperature-scaled NLL | Mean Platt NLL |
|---|---:|---:|---:|---:|
| [DenseNet-121](../reports/calibration/densenet121/platt_parameters.csv) | 1.161068 | 0.427957 | 0.425411 | 0.134883 |
| [EfficientNet-B0](../reports/calibration/efficientnet_b0/platt_parameters.csv) | 1.229136 | 0.464469 | 0.459569 | 0.136880 |

The negative log-likelihood (NLL) values measure fit on the same data used to estimate the calibration parameters. We evaluated calibration separately using ECE on the official test set.

The [ensemble](../src/cxr_cad/inference/ensemble.py) takes the arithmetic mean of the two Platt-calibrated probabilities for each disease. The maximum absolute difference between this mean and the ensemble probabilities in the original [NIH test evaluation](reproduction_guide.md#nih-test-evaluation) was approximately 7.5 × 10⁻¹⁰.

## NIH test results

The [test evaluator](../src/cxr_cad/evaluation/evaluate_nih.py) computed [per-disease metrics](../reports/test_evaluation/test_per_disease_metrics.csv) and an [overall summary](../reports/test_evaluation/test_summary.csv) for 25,596 images from 2,797 patients.

- **AUROC and AP** are unweighted means across the 14 diseases. We used `sklearn.metrics.average_precision_score` to compute AP.
- **Mean per-disease ECE** averages the ECE values computed separately for each disease using 15 equal-width bins. **Global ECE** pools all predictions across images and diseases. Use the [ensemble calibration curves](../reports/validation/reliability.png) with the [bin counts](../reports/validation/reliability_bins.csv) to identify sparsely populated bins.

### Without horizontal flips

| Model | Calibration | AUROC | AP | Mean per-disease ECE | Global ECE |
|---|---|---:|---:|---:|---:|
| DenseNet-121 | None | 0.804381 | 0.269877 | 0.298131 | 0.298131 |
| DenseNet-121 | Temperature | 0.804381 | 0.269877 | 0.303505 | 0.303503 |
| DenseNet-121 | **Platt** | **0.804381** | **0.269877** | **0.011974** | **0.009112** |
| EfficientNet-B0 | None | 0.787792 | 0.244758 | 0.327020 | 0.327020 |
| EfficientNet-B0 | Temperature | 0.787792 | 0.244758 | 0.333276 | 0.333276 |
| EfficientNet-B0 | **Platt** | **0.787792** | **0.244758** | **0.011936** | **0.011062** |
| Ensemble | None | 0.807768 | 0.271602 | 0.312575 | 0.312575 |
| Ensemble | Temperature | 0.808029 | 0.272085 | 0.318390 | 0.318390 |
| Ensemble | **Platt** | **0.808302** | **0.274402** | **0.011981** | **0.008994** |

All fitted Platt slopes were positive, so scaling preserved each model’s rankings within each disease. Individual AUROC and AP stayed the same while ECE fell. The ensemble can change the rankings because it averages probabilities after calibrating each model separately.

### With horizontal flips

For test-time augmentation (TTA), we calibrated the original and horizontally flipped views separately before averaging their probabilities.

| Model | Calibration | AUROC | AP | Mean per-disease ECE |
|---|---|---:|---:|---:|
| DenseNet-121 | None | 0.802309 | 0.271053 | 0.311417 |
| DenseNet-121 | Temperature | 0.802557 | 0.271775 | 0.316731 |
| DenseNet-121 | Platt | 0.802293 | 0.273449 | 0.016854 |
| EfficientNet-B0 | None | 0.789437 | 0.245544 | 0.340908 |
| EfficientNet-B0 | Temperature | 0.789530 | 0.245731 | 0.346153 |
| EfficientNet-B0 | Platt | 0.789647 | 0.246998 | 0.012602 |
| Ensemble | None | 0.806282 | 0.270325 | 0.326162 |
| Ensemble | Temperature | 0.806614 | 0.270986 | 0.331441 |
| Ensemble | Platt | 0.806771 | **0.277034** | 0.015979 |

Adding horizontal flips to the Platt ensemble raised AP from 0.274402 to 0.277034, lowered AUROC from 0.808302 to 0.806771, and raised mean per-disease ECE from 0.011981 to 0.015979. The main results use the original images without flips.

## Thresholds and operating points

The [operating point selector](../src/cxr_cad/evaluation/select_operating_points.py) fixes [126 thresholds](../reports/operating_points/thresholds_oof.csv) from OOF predictions across 3 model configurations, 14 diseases, and 3 criteria before reading test predictions or labels. A test prediction counts as positive when its probability **meets or exceeds the threshold**.

| Criterion | Selection rule on OOF predictions |
|---|---|
| `YoudenJ` | Maximize sensitivity + specificity − 1. Break ties by choosing the highest threshold. |
| `Sensitivity90` | Choose the highest threshold with sensitivity of at least 0.90. |
| `Specificity90` | Choose the lowest threshold with specificity of at least 0.90. |

### Model averages

Each value in the [test operating point summary](../reports/operating_points/operating_points_summary.csv) is a mean across 14 diseases. PPV and NPV denote positive and negative predictive value, respectively.

| Model | OOF criterion | Sensitivity | Specificity | PPV | NPV | F1 |
|---|---|---:|---:|---:|---:|---:|
| DenseNet-121 | YoudenJ | 0.8197 | 0.6271 | 0.1432 | 0.9749 | 0.2325 |
| DenseNet-121 | Sensitivity90 | 0.9479 | 0.3674 | 0.1061 | 0.9860 | 0.1827 |
| DenseNet-121 | Specificity90 | 0.6244 | 0.8158 | 0.1957 | 0.9608 | 0.2779 |
| EfficientNet-B0 | YoudenJ | 0.8068 | 0.6112 | 0.1354 | 0.9734 | 0.2210 |
| EfficientNet-B0 | Sensitivity90 | 0.9521 | 0.3203 | 0.1003 | 0.9845 | 0.1734 |
| EfficientNet-B0 | Specificity90 | 0.5739 | 0.8259 | 0.1887 | 0.9576 | 0.2637 |
| Ensemble | YoudenJ | 0.8316 | 0.6206 | 0.1442 | 0.9757 | 0.2340 |
| Ensemble | Sensitivity90 | 0.9442 | 0.3856 | 0.1084 | 0.9857 | 0.1863 |
| Ensemble | Specificity90 | 0.6309 | 0.8141 | 0.1944 | 0.9617 | 0.2774 |

For the ensemble, `Sensitivity90` gave the highest sensitivity and the lowest specificity and PPV. The ensemble’s highest F1 was 0.2774 at `Specificity90`, where DenseNet-121 scored 0.2779. The 90% targets governed OOF threshold selection and may not hold on the test set.

### Results by disease

The table combines [ranking metrics](../reports/disease_level_analysis/test_disease_ranking_metrics.csv) and [test classifications](../reports/operating_points/test_operating_points.csv) for the Platt ensemble without horizontal flips. AUROC and AP assess ranking. Sensitivity, specificity, PPV, and F1 use disease-specific `YoudenJ` thresholds. [Compare all three criteria](../reports/disease_level_analysis/test_disease_ranking_operating_points.csv).

| Disease | AUROC | AP | Sensitivity | Specificity | PPV | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Atelectasis | 0.7585 | 0.3182 | 81.0% | 56.0% | 21.1% | 33.5% |
| Cardiomegaly | 0.8892 | 0.3376 | 83.5% | 77.4% | 13.8% | 23.7% |
| Effusion | 0.8210 | 0.4962 | 89.9% | 54.9% | 30.6% | 45.7% |
| Infiltration | 0.7001 | 0.3927 | 86.2% | 35.9% | 29.6% | 44.0% |
| Mass | 0.8018 | 0.2767 | 79.2% | 64.8% | 13.9% | 23.6% |
| Nodule | 0.7383 | 0.1967 | 70.1% | 63.9% | 11.6% | 19.9% |
| Pneumonia | 0.7212 | 0.0454 | 84.1% | 42.4% | 2.7% | 5.2% |
| Pneumothorax | 0.8642 | 0.4035 | 84.0% | 74.3% | 27.5% | 41.4% |
| Consolidation | 0.7429 | 0.1569 | 90.9% | 40.4% | 10.4% | 18.7% |
| Edema | 0.8497 | 0.1693 | 91.4% | 60.9% | 8.1% | 14.8% |
| Emphysema | 0.9128 | 0.4006 | 86.9% | 80.8% | 16.8% | 28.2% |
| Fibrosis | 0.8201 | 0.0980 | 66.7% | 82.1% | 6.1% | 11.1% |
| Pleural_Thickening | 0.7619 | 0.1280 | 78.7% | 60.2% | 8.5% | 15.3% |
| Hernia | 0.9345 | 0.4220 | 91.9% | 74.7% | 1.2% | 2.4% |

- **Effusion** had the highest AP, PPV, and F1. **Pneumothorax** exceeded 70% on both sensitivity (84.0%) and specificity (74.3%).
- **Hernia** had the highest AUROC at 0.9345, yet only [86 of the 25,596 test images were positive](../reports/disease_level_analysis/test_disease_prevalence.csv). At this threshold, only 1.2% of images classified as positive carried a positive label.
- **Infiltration** had the lowest AUROC at 0.7001 and a specificity of 35.9%. **Pneumonia** showed weak ranking and classification performance, with AP of 0.0454, PPV of 2.7%, and F1 of 5.2%.
- **Fibrosis** had the highest specificity (82.1%) and lowest sensitivity (66.7%) of the 14 diseases.

## Limitations

1. **Labels and resolution.** NIH labels come from automated extraction of image-level findings from radiology reports. They cannot establish lesion location or independent reader agreement. Resizing images to 224 × 224 can obscure subtle findings.
2. **Class imbalance and distribution shifts.** All 14 diseases had higher positive rates in the test set than in the training and validation set. Prevalence affects PPV and NPV but cannot fully explain changes in specificity. Even a few false positives can reduce PPV for rare findings.
3. **Calibration transfer.** We estimated calibration parameters from fold-model predictions and applied them to models retrained on the full training and validation set. The larger training sample may change the distribution of scores.
4. **Experimental scope.** We compared only two models and used no training augmentation. We varied gamma only for DenseNet-121 and fixed it at 0 for EfficientNet-B0.
5. **External generalization.** A single NIH test set cannot establish performance across hospitals, equipment, imaging protocols, or patient populations. Operating points chosen by statistical criteria require validation on independent cohorts. [External validation plan](validation_analysis.md).
