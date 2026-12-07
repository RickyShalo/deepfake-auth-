# Evaluation protocol

## Inputs and pairing

Run commands from the project root with the project Python environment active. For this run, local discovery found model weights and a mirror revision pointer but no accessible original test images or test parquet shards. The ignored `.runtime/benchmark/verified-inputs.zip` now contains the inputs for an offline rerun.

If the cache is unavailable, launch a fresh project-owned guest with the isolated configuration and a 16 GiB disk. Run `research/acquire_dataset.py` via the guest’s Python 3.12 using localhost SSH. It checks guest isolation, obtains the Kaggle v2 archive and the pinned mirror’s two test shards, checks their digests, and packages only the test data and source metadata. Copy `/tmp/deepfake-auth-data/verified-inputs.zip` via localhost SSH to the cache. Compare the guest and host bundle SHA-256 before use. ZIP container timestamps can differ on fresh builds. Delete the disposable guest and temporary keys after transfer. [Isolation](SECURITY.md) · [Acquisition script](../research/acquire_dataset.py)

```sh
python research/prepare_manifest.py .runtime/benchmark/verified-inputs.zip
python research/evaluate.py .runtime/benchmark/verified-inputs.zip
python research/reproduce_original.py
python research/summarize.py
```

The manifest builder derives ground truth from official named folders, verifies Kaggle CSV labels, and matches both bytes and class to the mirror, including multiplicity. In sorted shard order it reproduces the original reservoir sampler with one Python random generator seeded with 42 and a 500-image reservoir per class. The numbered historical aliases identify reservoir positions. Every run uses the same manifest. Test labels are used only for reporting and reproducing the pre-existing balanced sample.

## Detector comparison

1. The archived script classifies the whole RGB image. The independent replay runs the actual original extractor and evaluator from Git commit `aa0c8cb` in a temporary directory. It verifies 1,000 extracted file hashes and saves the new predictions without overwriting historical records. The replay checks both source files against their original Git blob IDs before executing them.
2. For each of the 20,000 test images, the paired evaluator uses the same classifier and fixed 0.50 decision boundary on the whole image and on the app’s MTCNN face crop. It calls the production face-analysis and scoring functions. We compute metrics for all whole images, for successful crops, and for the whole-image predictions on exactly those crop-eligible images.
3. If the app cannot localize exactly one qualifying face, record its error and leave the crop score empty. Operational screening treats localization failures as rejections and reports a separate matrix. An unscored input cannot contribute to classifier ROC-AUC.
4. Re-evaluate the reconstructed 1,000-image subset both ways and pair the historical predictions by alias. The summary checks keys, sample counts and the saved threshold decisions. All thresholds and weights remain fixed.

Metrics take synthetic as positive. Matrices use actual rows and predicted columns in real, fake order. False-positive rate is FP/(TN+FP). False-negative rate is FN/(TP+FN). ROC-AUC uses the continuous Deepfake score. Precision, recall and F1 use the fixed cutoff. The held-out split is balanced, so observed precision is specific to this prevalence.

The paired run scores one image at a time on CPU using four PyTorch threads. Whole-image timing starts after decode and includes the image processor and ViT. Crop timing starts before localization and includes MTCNN, extraction, crop and detector when reached. Mean latency for successful crops and for all attempted crops is available in the JSON. Authentication timing covers one full photo verification call, including template lookup. Image decoding, model startup, enrollment and web transport are outside these measurements. Historical and independent replay timings use the original script’s CPU settings. Timing comparisons across runs are descriptive.

## Complete photo verification

Create a temporary template through the unmodified enrollment function using the three repository enrollment images. Confirm a reused enrollment photo passes as a positive control. Submit the reconstructed 500 real and 500 fake images individually to the unmodified photo-verification function against that fixed name. Record the executed decision stage, verdict, displayed cosine similarity when reached and verification time. Read model-score precision for the detector comparison from the classifier, not the rounded UI message.

This measures end-to-end photo decisions for a fixed claim and their reasons. The dataset lacks identity-labeled repeat captures and moving presentations. Genuine-user performance, identity ROC, camera-challenge completion and physical replay resistance therefore require different trials. [Known limitations](LIMITATIONS.md)

## Output and reruns

Immutable archived predictions are in `results/predictions.csv`. Current machine-readable outputs live in `results/validation/`. The evaluator checks protocol and manifest before resuming a saved prefix. For independent timing measurements, use a separate local copy with an empty validation output directory and rebuild the manifest. Per-image timings will vary. Weight hashes and runtime settings identify the measured model artifacts. [Run protocol](../results/validation/protocol.json)

The original replay also loads the archived enrollment, face-processing and photo-verification modules by their local Git blob IDs into the temporary working directory. It enrolls the same template and runs the same 1,000 claims. The report compares gate reason, verdict and the similarity displayed to four decimals for each pair. These modules must be available in the local Git object database. [Replay outputs](../results/validation/original-replay/)

### Reading the prediction table

Each row is one official test path. `actual` uses the project label convention. `sha256` hashes the encoded JPEG. A populated `legacy_image` identifies one of the 1,000 paired reproduction inputs. `whole_*` and `crop_*` contain the independent detector observations. A nonempty `face_error` explains a missing crop score. `auth_*` is populated only for the fixed-template trials. An empty cosine field means identity matching was never reached. All timing columns are seconds. The aggregate report uses milliseconds for readability. [Dataset and shard digests](../results/validation/dataset.json)

## Subsequent detector study

For training-only probes, duplicate filtering, candidate selection, calibration and external evaluation, see the [detector development protocol](DETECTOR_DEVELOPMENT.md).
