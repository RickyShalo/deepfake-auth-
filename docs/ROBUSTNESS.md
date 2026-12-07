# Paired corruption study

The experimental detector’s clean F1 was 0.9922 on this panel. Its fixed threshold missed 62 of 64 synthetic images after substantial JPEG recompression and all 64 in the strongest additive-noise condition. Identity verification and localization sometimes failed separately. A successful rejection of a login can therefore coexist with a missed synthetic image.

## Inputs and decisions

A fixed seed (624019) selected 64 real and 64 synthetic images from the deduplicated Kaggle comparison half by source hash, independently of saved scores. The panel also contained the three repository enrollment images and the separate repository probe. The same 132 sources received every condition: clean, then three fixed severity levels in 15 families (6,072 source-condition pairs). Every transform starts from the original RGB pixels. Source-hash and family determine the random field or direction, shared across severity levels and both detectors. Explicit JPEG conditions perform one encode/decode. The other conditions stay in memory. No participant images or external holdout images entered the experiment.

Community Forensics scored the complete frame at raw logit ≥5.499437332153321. The deployed incumbent fallback scored the qualifying tight crop at probability ≥0.50. The paired-localized view in the metrics CSV compares both detectors on exactly the same eligible inputs. Both configurations used the same scalar CPU MTCNN localization, 0.95 confidence gate, clean three-photo FaceNet template and cosine cutoff 0.60. The script also calculated identity similarity independently of detector rejection to attribute gate effects. Full photo verdicts retain the normal gate order. Two-frame gesture completion requires a separate time-ordered trial.

| Family | Mild | Intermediate | Substantial |
|---|---|---|---|
| Gaussian noise, 8-bit channel SD | 1 | 6 | 18 |
| Salt-and-pepper, fraction of pixels | 0.0005 | 0.005 | 0.025 |
| Gaussian blur, reference-pixel radius | 0.25 | 1 | 2.5 |
| Horizontal motion blur, reference-pixel length | 3 | 7 | 15 |
| Brightness or contrast, decreased factor | 0.97 | 0.78 / 0.75 | 0.50 / 0.45 |
| Brightness or contrast, increased factor | 1.03 | 1.22 / 1.25 | 1.50 / 1.60 |
| Color saturation factor | 0.96 | 0.65 | 0.20 |
| Rotation, degrees | 0.5 | 4 | 12 |
| Translation per axis, fraction of dimension | 0.003 | 0.025 | 0.08 |
| JPEG quality, 4:2:0 | 98 | 85 | 60 |
| Bicubic reduction then restoration, linear scale | 0.94 | 0.65 | 0.35 |
| Dim capture: brightness, blur radius, noise SD | 0.97, 0.25, 1 | 0.82, 0.75, 5 | 0.60, 1.6, 12 |
| Message copy: linear scale, JPEG quality | 0.94, 97 | 0.65, 85 | 0.40, 65 |

Blur sizes scale from a 256-pixel short edge. Motion kernels have odd integer lengths. Rotation and translation use reflected boundaries and linear interpolation. Severity indicates transform strength. Perceptibility depends on the source and display. The two compound conditions approximate common capture or sharing changes. [Exact transforms](../research/milestone/corruptions.py) · [Machine-readable protocol](../results/robustness/protocol.json)

## Detection and score shifts

![FPR and FNR curves across corruption severity for both detectors](../results/robustness/detector-curves.png)

The table uses each detector’s configured input and includes only scored images. F1, FPR and FNR use each deployed cutoff. ROC-AUC measures ranking across cutoffs. Full severity curves and matched denominators are available in the metrics file.

| Input | Model | Scored | AUC | F1 | FPR | FNR |
|---|---|---:|---:|---:|---:|---:|
| clean | community | 128 | 0.9998 | 0.9922 | 1.6% | 0.0% |
| clean | incumbent | 124 | 0.5271 | 0.0822 | 10.0% | 95.3% |
| gaussian noise | community | 128 | 0.8123 | 0.0000 | 0.0% | 100.0% |
| gaussian noise | incumbent | 125 | 0.5710 | 0.2921 | 19.7% | 79.7% |
| jpeg | community | 128 | 0.9609 | 0.0606 | 0.0% | 96.9% |
| jpeg | incumbent | 124 | 0.5380 | 0.0822 | 10.0% | 95.3% |
| resample | community | 128 | 0.9504 | 0.2933 | 0.0% | 82.8% |
| resample | incumbent | 123 | 0.5908 | 0.4909 | 32.2% | 57.8% |
| dim capture | community | 128 | 0.5918 | 0.0000 | 0.0% | 100.0% |
| dim capture | incumbent | 126 | 0.5534 | 0.5612 | 58.1% | 39.1% |
| message copy | community | 128 | 0.9258 | 0.1972 | 0.0% | 89.1% |
| message copy | incumbent | 124 | 0.5878 | 0.3542 | 25.0% | 73.4% |

Median synthetic Community Forensics logits fell from **12.75 clean** to **−2.01** at JPEG quality 60. The median within-image change was **−14.18**. The decision cutoff stayed at 5.49943733. The incumbent’s low clean recall and changing crop eligibility make aggregate rejection counts a poor proxy for its classification quality. The score-shift file reports class-specific 10th, 50th and 90th percentiles for both scores and paired differences. [All metrics and confusion matrices](../results/robustness/detector-metrics.csv) · [Score distributions](../results/robustness/score-shifts.csv)

## Localization, identity and photo authentication

![Localization failures and repeated-template acceptance at each severity](../results/robustness/gates-curves.png)

MTCNN localized 60/64 real and 64/64 synthetic faces in the clean panel. Across conditions the counts ranged from 58–62 real and 61–64 synthetic. Community Forensics accepted all 138 repeated enrollment-photo controls (three sources × 46 conditions). The incumbent accepted 131/138. The separate repository probe passed 43/46 Community Forensics photo checks and 5/46 incumbent checks. In the substantial dim-capture condition its cosine fell from 0.8055 clean to 0.5670, below 0.60.

Across 2,944 synthetic file-condition pairs per configuration, neither photo pipeline accepted a claim against this one template. One real file-condition pair received an acceptance with Community Forensics, and none did with the incumbent. The public corpus supplies neither trusted claim identities nor independent users for this experiment. These counts measure behavior against one fixed template. Repeated views of one source are correlated. Population biometric error rates and physical attack success require separate trials. [Stage counts and cosine shifts](../results/robustness/gate-results.csv) · [Paired measurements](../results/robustness/paired.csv) · [Independent result checks](../results/milestone/verification.txt)

## Reproduce and interpret

The original execution used local float32 inference on Metal, with CPU face localization and embeddings. One item per clean batch was checked against scalar detector inference when localization succeeded. Community Forensics also underwent a separate 48-image runtime-to-lock check. With only 64 images per source class, one error changes the whole-image class rate by 1.56 percentage points. These curves describe sensitivity on a previously used development population. They cannot establish sub-percent error rates or transfer to new generators, camera devices or presentation media.

```sh
DFA_DEVICE=mps OMP_NUM_THREADS=2 .venv/bin/python research/milestone/corruption_study.py
.venv/bin/python research/milestone/summarize_corruptions.py
```

The study froze all models and thresholds. Any later robustness training or recalibration needs separate development data and a fresh independent evaluation. Deliberate adversarial manipulation is a separate controlled security question. [Security scope](SECURITY.md)
