# Detector comparison

**community-whole-pretrained** won the prespecified comparison. At the threshold fixed on calibration for 1% real-image false positives, its observed all-attempt FPR was 1.05% and its FNR was 0.29%. Its conditional ROC-AUC was 0.9998. Median single-image inference was 11.58 ms on this host.

![Low false-positive region on validation and source-specific rejection at the frozen threshold](../results/development/detector-comparison.png)

Dots mark each model’s threshold selected on the calibration half. Flagging a real image is an error. Flagging a synthetic image is a detection.

## Kaggle development results

F1 uses the calibrated 0.50 boundary. FPR and FNR below use the locked 1% calibration operating point and count an unscored crop as a rejection. The machine-readable table also reports conditional error rates at both operating points, calibration before and after Platt scaling, and memory. [Leaderboard](../results/development/leaderboard.csv)

| Candidate | Scored | ROC-AUC | F1 | FPR | FNR | Brier | ECE | Median / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| community-whole-pretrained | 9,451 | 0.9998 | 0.9943 | 1.05% | 0.29% | 0.0041 | 0.0018 | 11.58 / 12.04 |
| clip-whole-mlp | 9,451 | 0.9981 | 0.9787 | 1.33% | 3.10% | 0.0151 | 0.0026 | 6.54 / 6.77 |
| dino-whole-mlp | 9,451 | 0.9959 | 0.9691 | 1.13% | 6.65% | 0.0222 | 0.0037 | 7.67 / 8.18 |
| clip-whole-logistic | 9,451 | 0.9931 | 0.9563 | 1.17% | 11.89% | 0.0306 | 0.0017 | 6.54 / 7.09 |
| clip-whole-xgboost | 9,451 | 0.9747 | 0.9123 | 1.05% | 32.33% | 0.0607 | 0.0051 | 6.79 / 7.40 |
| dino-whole-logistic | 9,451 | 0.9762 | 0.9159 | 0.76% | 37.82% | 0.0587 | 0.0051 | 7.20 / 7.58 |
| dino-whole-xgboost | 9,451 | 0.9546 | 0.8779 | 1.21% | 46.97% | 0.0843 | 0.0087 | 7.64 / 8.08 |
| baseline-whole-pretrained | 9,451 | 0.5186 | 0.2346 | 0.99% | 98.71% | 0.2489 | 0.0121 | 10.22 / 10.48 |
| sdxl-whole-pretrained | 9,451 | 0.5181 | 0.1897 | 0.93% | 99.55% | 0.2492 | 0.0135 | 22.72 / 24.10 |
| clip-pad-mlp | 9,349 | 0.9917 | 0.9526 | 2.82% | 15.22% | 0.0332 | 0.0058 | 18.56 / 22.16 |
| dino-pad-mlp | 9,349 | 0.9895 | 0.9475 | 2.82% | 19.59% | 0.0375 | 0.0059 | 19.82 / 23.36 |
| community-pad-pretrained | 9,349 | 0.9736 | 0.9117 | 2.86% | 38.40% | 0.0622 | 0.0075 | 19.40 / 21.96 |
| clip-pad-logistic | 9,349 | 0.9678 | 0.9031 | 2.98% | 41.52% | 0.0685 | 0.0084 | 16.16 / 18.70 |
| dino-pad-logistic | 9,349 | 0.9524 | 0.8800 | 2.98% | 52.74% | 0.0845 | 0.0103 | 17.49 / 20.24 |
| clip-pad-xgboost | 9,349 | 0.9344 | 0.8510 | 2.86% | 56.47% | 0.1020 | 0.0122 | 16.74 / 20.15 |
| dino-pad-xgboost | 9,349 | 0.9141 | 0.8285 | 3.10% | 66.22% | 0.1175 | 0.0075 | 18.29 / 21.65 |
| community-tight-pretrained | 9,349 | 0.8880 | 0.7906 | 2.92% | 80.99% | 0.1361 | 0.0253 | 19.50 / 21.68 |
| sdxl-pad-pretrained | 9,349 | 0.5328 | 0.3201 | 3.06% | 99.44% | 0.2489 | 0.0136 | 31.05 / 33.61 |
| baseline-pad-pretrained | 9,349 | 0.4826 | 0.0000 | 2.92% | 99.44% | 0.2495 | 0.0002 | 18.28 / 20.89 |
| baseline-tight-pretrained | 9,349 | 0.4704 | 0.0000 | 2.80% | 99.51% | 0.2495 | 0.0002 | 18.35 / 20.90 |
| sdxl-tight-pretrained | 9,349 | 0.5640 | 0.4347 | 2.90% | 99.58% | 0.2470 | 0.0170 | 31.60 / 34.13 |

Winner profiling recorded a process high-water RSS of 554 MiB and 155 MiB allocated by the Metal driver. These unified-memory counters can overlap. Timings cover in-memory encoded image through local decision, including localization for crop variants. The host has an Apple M5 Pro and 48 GiB of unified memory. Each profile uses eight warmups and 64 measured inputs. The latency suite ran separately from batched inference and training. Other host workloads were uncontrolled.

## Locked DiffusionFace check

The fixed sample contained 2,000 images. The similarity filter retained 1,974, including 989 real, 488 ADM and 497 SD 2.1 images. The one-time evaluation used thresholds, classifier parameters and calibration from Kaggle development. [External sample and exclusions](../results/development/external-inventory.csv)

| Candidate | Scored / attempted | ROC-AUC | F1 | Brier | ECE | Real rejected | ADM rejected | SD 2.1 rejected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| community-whole-pretrained | 1974/1974 | 0.9883 | 0.9203 | 0.0635 | 0.0631 | 26/989 | 488/488 | 389/497 |
| baseline-whole-pretrained | 1974/1974 | 0.6105 | 0.2278 | 0.2465 | 0.0200 | 2/989 | 2/488 | 2/497 |

Real rejections are false positives. Rejections for the two synthetic sources show detection coverage at the same operating point. The external result has no role in choosing a replacement from the validation table. Source-specific effects, capture conditions and pretraining overlap constrain interpretation.

[Frozen decision](../results/development/locked.json) · [External metrics and confusion matrices](../results/development/external-metrics.json) · [Protocol and research notes](DETECTOR_DEVELOPMENT.md)

## Locked operating point

The decision threshold is a fake-positive raw logit of 5.49943733. The table uses this threshold for every decision and gives 95% Wilson intervals for the real false-positive rate.

| Dataset | TN | FP | FN | TP | Accuracy | Precision | Recall | F1 | FPR (95% interval) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Kaggle comparison | 4917 | 52 | 13 | 4469 | 99.31% | 98.85% | 99.71% | 0.9928 | 1.05% (0.80%–1.37%) |
| DiffusionFace | 963 | 26 | 108 | 877 | 93.21% | 97.12% | 89.04% | 0.9290 | 2.63% (1.80%–3.82%) |

## Interpretation

The selected detector reached 99.71% synthetic recall at the primary development operating point and met the latency target. The development protocol therefore stopped before fine-tuning. CPU batch-one median / p95 was 42.10 / 53.27 ms, with 604 MiB peak process RSS. Memory is a process high-water measurement within a backbone profile, shared across its view and head runs.

### Face localization and authentication

On 4,969 real and 4,482 synthetic comparison images, requiring exactly one confident face before the winning whole-image detector raised real rejections to 146 (2.94%). The two stages passed 12 synthetic images (0.27%). Identity matching, challenge completion and live camera capture are outside this measurement. [Gate counts](../results/development/mandatory-face-gate.json)

Tight crops covered a median of 39–41% of the frame in the comparison set. Padded crops covered 57–58%. The locator failed on 94 real and eight synthetic images. Those 94 rejections alone exceed the 1.5% real-image budget for any candidate requiring a qualifying crop. [Crop audit](../results/development/crop-audit.json)

| Community Forensics view | Paired images | Whole-image AUC | Crop AUC |
|---|---:|---:|---:|
| community-pad-pretrained | 9,349 | 0.99984 | 0.97364 |
| community-tight-pretrained | 9,349 | 0.99984 | 0.88802 |

The saved baseline reproduced the app’s 0.50 decision on 255 of 255 jointly scored whole and tight inputs in the parity check. [App parity](../results/development/baseline-parity.json) · [All paired views](../results/development/matched-views.csv)

### Image processing sensitivity

The following post-lock check uses the same 500 real and 500 synthetic comparison images in every condition. FPR and FNR use the frozen 1% calibration threshold.

| Input | Scored | ROC-AUC | FPR | FNR |
|---|---:|---:|---:|---:|
| original | 1,000 | 0.9998 | 1.40% | 0.40% |
| jpeg95 | 1,000 | 0.9997 | 1.60% | 0.60% |
| jpeg80 | 1,000 | 0.9942 | 0.00% | 41.80% |
| resize128 | 1,000 | 0.9922 | 0.20% | 31.40% |

At JPEG quality 80, the locked threshold missed 209 of 500 synthetic faces, compared with 2 on the original bytes. The high ROC-AUC under recompression coexists with a large loss in detection at the fixed operating point.

### Deployment decision

On the retained DiffusionFace images, the development threshold produced 2.63% real false positives and missed 10.96% synthetic faces. Calibration on Kaggle yielded a Brier score of 0.0041 on its comparison half and 0.0635 on these external images. The two generators and the real-image source constrain how far these numbers transfer. The study used the external set once and made no model or threshold adjustments from its scores.

The observed external real-image FPR exceeded the 1.5% development acceptance ceiling. DiffusionFace ADM and SD 2.1 are individually reported because combining them obscures their different detection rates.

The application continues to use the incumbent. A deployment decision requires a representative genuine-camera false-rejection measurement and independent evidence on the intended attack types. This experiment contains no face-swap, physical presentation or live authentication trials. [Processing predictions](../results/development/processing-stress.csv)

### Batch and single-image parity

The batch-one profile repeated 72 calibration images per candidate and device. Small numerical differences and changes in localized crop coordinates can change a score. dino-pad-xgboost on MPS had 0 coverage differences. Operating-point decisions differed on 1 of 72 checks. dino-pad-xgboost on CPU had 0 coverage differences. Operating-point decisions differed on 1 of 72 checks.

[Operating points and Wilson intervals](../results/development/operating-points.csv) · [Independent verification](../results/development/verification.txt)
