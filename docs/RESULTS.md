# Results

## Historical benchmark and reproduction

The archive contains 500 real and 500 synthetic decisions. Its raw CSV averages 98.46 ms per image, while the PDF screenshot reports 83.4 ms. The comparison table uses the CSV as the timing reference. [Archived records](../results/predictions.csv) · [Historical report](reports/Project3.pdf)

The four-thread whole-image comparison reproduced all 1,000 archived decisions. Its largest absolute Deepfake-score difference was 0.00000265. The separate unmodified script replay reproduced all 1,000 archived scores exactly. The current application localized 990 single faces on these inputs. It correctly flagged 31 of 499 scored synthetic images, and flagged 44 of 491 scored real images. Ten images had no qualifying single-face crop.

## Photo authentication and controls

The present run enrolled a temporary template from the three repository photos and accepted the reused enrollment image with cosine similarity 0.8874 and Deepfake score 0.0948. The 1,000 distinct dataset images submitted to that one fixed claim all received a rejection. Of the 500 synthetic images, 468 reached identity matching and failed there, 31 failed the synthetic-image check and one failed localization. For the 500 real images the corresponding counts were 447, 44 and 9. These decisions establish which gates contributed for this claim. The real-image class supplies no same-person ground truth.

In the earlier five-portrait synthetic control, the detector flagged one generated portrait at 0.6621. Identity matching rejected the other four. In the motion check, all three digital stills had zero head-roll change. Each direction failed on the two-photo prerecorded slideshow, whose frames measured 2.9130° and 2.7639° (change −0.1491°). One complete camera request also rejected an unchanged image after the model gates passed. Each direction reuses an input. There were three independent stills and one slideshow. [Generated decisions](../results/generated_faces.csv) · [Motion measurements](../results/liveness_controls.csv)

## Complete official split

The complete test contained 10,000 real and 10,000 synthetic images. The application obtained a qualifying crop for **19,811 of 20,000**. Of the scored fakes it flagged **540 of 9,983**. Its 94.59% false-negative rate measures misses among localized synthetic faces. The app’s synthetic-image screen provides little separation on this dataset at the fixed operating point. The whole-image and crop rows below use the same source bytes.

### Classification and timing

Fake is positive. F1 and ROC-AUC are on a 0–1 scale. Mean milliseconds cover the procedure indicated. Screen rows count localization failure as rejection and include every attempt. Their missing face scores preclude an all-attempt ROC-AUC. The metrics file also includes median latency and mean latency over all attempted inputs, including localization failures.

| Evaluation | Evaluated | Accuracy | Precision | Recall | F1 | ROC-AUC | FPR | FNR | Mean ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Archived 1,000 | 1,000 | 51.60% | 51.41% | 58.40% | 0.5468 | 0.5265 | 55.20% | 41.60% | 98.46 |
| Original script rerun | 1,000 | 51.60% | 51.41% | 58.40% | 0.5468 | 0.5265 | 55.20% | 41.60% | 45.60 |
| Original sample, whole image | 1,000 | 51.60% | 51.41% | 58.40% | 0.5468 | 0.5265 | 55.20% | 41.60% | 40.56 |
| Original sample, whole, crop-eligible only | 990 | 51.72% | 51.87% | 58.32% | 0.5491 | 0.5289 | 54.99% | 41.68% | 40.56 |
| Original sample, app crop | 990 | 48.28% | 41.33% | 6.21% | 0.1080 | 0.5043 | 8.96% | 93.79% | 48.91 |
| Original sample, app screen, all attempts | 1,000 | 47.90% | 37.65% | 6.40% | 0.1094 | — | 10.60% | 93.60% | 48.54 |
| Official test, whole image | 20,000 | 51.38% | 51.22% | 57.76% | 0.5430 | 0.5260 | 55.00% | 42.24% | 40.62 |
| Official test, whole, crop-eligible only | 19,811 | 51.48% | 51.66% | 57.73% | 0.5453 | 0.5269 | 54.86% | 42.27% | 40.62 |
| Official test, app crop | 19,811 | 48.10% | 39.16% | 5.41% | 0.0951 | 0.4819 | 8.54% | 94.59% | 48.85 |
| Official test, app screen, all attempts | 20,000 | 47.73% | 35.52% | 5.57% | 0.0963 | — | 10.11% | 94.43% | 48.50 |

### Confusion matrices

Each row gives the four cells of one matrix. TN counts real images called real, FP real called fake, FN fake called real and TP fake called fake.

| Evaluation | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Archived 1,000 | 224 | 276 | 208 | 292 |
| Original script rerun | 224 | 276 | 208 | 292 |
| Original sample, whole image | 224 | 276 | 208 | 292 |
| Original sample, whole, crop-eligible only | 221 | 270 | 208 | 291 |
| Original sample, app crop | 447 | 44 | 468 | 31 |
| Original sample, app screen, all attempts | 447 | 53 | 468 | 32 |
| Official test, whole image | 4,500 | 5,500 | 4,224 | 5,776 |
| Official test, whole, crop-eligible only | 4,436 | 5,392 | 4,220 | 5,763 |
| Official test, app crop | 8,989 | 839 | 9,443 | 540 |
| Official test, app screen, all attempts | 8,989 | 1,011 | 9,443 | 557 |

The full split had 172 real and 17 fake images with no qualifying crop. Combining that gate with the detector, the application’s screening stage passed 8,989 real and 9,443 fake images, and rejected 1,011 real and 557 fake images. Identity matching is a later stage. On identical crop-eligible inputs, preprocessing changed 9,790 threshold decisions. Mean processing time across all attempted crops, including localization failures, was 48.50 ms.

### Implementation checks

The independent run of the original extractor and detector produced 0 decision differences from the archived predictions. Maximum absolute score difference was 0. The pre-challenge and current photo verifiers had 0 verdict differences, 0 gate-reason differences and 0 displayed-similarity differences across the same 1,000 fixed-template claims. Mean full photo-verification latency was 55.52 ms for the original and 55.53 ms for the current implementation.

[All 20,000 paired predictions](../results/validation/predictions.csv) · [Machine-readable metrics](../results/validation/metrics.json) · [Independent original replay](../results/validation/original-replay/) · [Methods and timing boundaries](METHODOLOGY.md) · [Interpretation limits](LIMITATIONS.md)

## Subsequent detector study

The local comparison of 21 candidates uses a separate development protocol and a locked external evaluation. [Detector results](DETECTOR_RESULTS.md) · [Selection protocol](DETECTOR_DEVELOPMENT.md)

## Functional milestone

The [integration results](MILESTONE.md) record actual page scores and gate decisions for the experimental and incumbent configurations. The [corruption study](ROBUSTNESS.md) uses paired observations with fixed thresholds. Human-operated trial evidence and summaries remain in the ignored private trial directory.
