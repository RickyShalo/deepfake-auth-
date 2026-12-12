# What the experiments showed

**Keep login and research separate.** The [running verifier](ARCHITECTURE.md) checks identity, image origin and the requested movement. A research score can answer a narrower question, such as who appeared earlier in a recording. It cannot supply a missing face or prove someone responded to a new prompt.

These are aggregate findings from earlier experiments. No fresh human trial was run for this release. A scheduled comparison includes failures before scoring. A scored comparison requires usable evidence. Multiple views, repeated visits, transformed copies and claims against different references can share the same person or source.

## Phases 1–5 · What to preserve

| Phase | Experiment | Finding |
| --- | --- | --- |
| 1A | Give the forensic detector a second, contrast-adjusted image. | A direct raw-score cutoff reproduced logistic recalibration decisions. Adding the second score failed the required reduction in missed synthetics. |
| 1B | Apply local contrast adaptation before FaceNet. | Embeddings were more stable under digital darkening. On ChokePoint at cosine 0.60, the change repaired four genuine errors and introduced 21. Lighting, viewpoint and camera varied together. |
| 1C–1D | Store multiple views and predict a withheld pose. | Every matcher accepted all 369 scorable genuine probes in the four-way comparison. Another 27 of 396 failed before scoring. Turn direction helped predict appearance, but the verification ceiling left no scored owner errors to repair. |
| 2 | Predict landmarks and choose when to inspect a recording. | Lower error on five projected points did not establish physical deformation tracking. A fixed schedule often used the available reads more effectively. |
| 3 | Test confidence, duplicated observations and conflicting evidence. | Forecast error, image classification and current prompt response have different targets. No shared confidence scale justified allowing one to override another. |
| 4 | Compare the frozen forensic model's final feature vector with its scalar score. | A new readout improved ranking on development images. Performance at a fixed false-alarm budget remained uncertain. |
| 5 | Explain the first failed check. | The display preserved verdicts and first reasons on ten digital fixtures per detector. This checks software behavior only. |

A follow-up forensic comparison used 512 additional development images. On 1,031 nearly tied real–synthetic pairs, the vector readout ordered 77.3% correctly versus 48.1% for the original score. Pairs shared source images. In simulated dim conditions the research cutoff still missed **227/256 synthetics** and flagged **6/256 real images**. Better ranking alone would have been a poor reason to change the login screen.

## Phase 6 · Can a prediction guide a new observation?

An independent YuNet and SFace pipeline forecast appearance and position, then adjusted how much weight it gave measured observations. On the FRMDB assessment walks, five of 64 scheduled owner clips lacked usable evidence. Of 960 scheduled wrong-person claims, 885 could be scored. Each method used its own calibration cutoff.

| Method | Owner matches / 64 scheduled | Wrong matches / 885 scored |
| --- | ---: | ---: |
| Uniform mean | 17 | 4 |
| Weight by squared embedding length before normalization | 21 | 7 |
| Predictive observer | 22 | 6 |

The observer failed the planned comparison against all four primary alternatives. Simple weighting recovered most of the gain over uniform pooling. Separately, the forensic vector's advantage on StyleGAN did not transfer to dim, content-matched neural reconstructions. A reconstruction changes processing while preserving the subject. It cannot establish transfer to a new full-image generator.

## Phase 7 · Detail and forgetting

**Resolution.** Only 404 of 1,664 scheduled development walk slots produced a usable face. Of those, 391 boxes were narrower than 112 pixels. Enlarging the input cannot recover detail the camera never measured. No more expensive representation justified replacing the 112 × 112 SFace reference on these panels.

**Memory.** Four VidTIMIT development people each contributed two later visits. Researchers combined eight earlier views, three missing slots and the same fresh observations across methods. Swapping the earlier person created an artificial change. The table reports decisions after four fresh views, using separately calibrated rules.

| Rule | Current person matched / 8 | Earlier person still matched / 8 |
| --- | ---: | ---: |
| Uniform mean | 8 | 8 |
| Learned observer | 8 | 1 |
| Simple reset | 8 | 0 |
| Current view alone | 8 | 0 |

The corrected observer distinguished all eight changes from all eight same-person returns at its change gate. Reducing the weight of history still left one stale match. **Simple reset performed better on that outcome.** The eight changes share four people and reused donors. There was no witnessed handover or fresh 1,000-person study.

**Image origin.** The forensic vector detected 178/288 StyleGAN observations using delivered RGB versus 154/288 after shrinking to 112 × 112 and enlarging again. Real-image flags rose from 1/288 to 2/288, failing the planned criterion. The three digital conditions reused 96 sources per class and had separate calibration. These counts describe a research readout, independent of the identity experiment.

## Phase 8 · What the preview demonstrates

The [supervised replay](PHASE8.md) shows how new evidence revises a match. The Hadamard-test simulation compares a classical cosine with an exact simulated overlap and a noisy finite-shot estimate. Increasing shots changes measurement precision without adding identity evidence. No hardware advantage, validated webcam accuracy or improvement in authentication follows.

See the [project overview](../README.md) for setup. To test generalization, a future study would need independently witnessed changes, later visits, challenging negatives and enough people to compare errors at similar achieved wrong-person rates.
