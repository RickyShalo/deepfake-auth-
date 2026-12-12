# Models and operating points

[Installation](PLATFORMS.md) · [Provider terms and credits](ASSETS.md) · [Research preview](PHASE8.md)

- **MTCNN** uses a cascade of pretrained networks to locate boxes and landmarks. Exactly one detection at confidence ≥ 0.95 is required. The eye line provides a tilt estimate. Poor resolution, glare and occlusion can prevent localization.
- **Community Forensics ViT-S** processes the RGB frame independently of the detected face crop. The pinned image processor resizes the short side to 440, takes a 384 × 384 center crop and applies CLIP normalization. The pretrained classifier reads spatial patches and emits a raw logit. Park and Owens report training on 2.7 million generated examples from 4,803 models and a comparable authentic set. Texture, background or processing differences may influence the score. The output cannot identify a specific artifact, generator or intent.
- **FaceNet-style InceptionResnetV1**, pretrained on VGGFace2, encodes a standardized 160 × 160 face into 512 values. The team averages accepted vectors and normalizes the template. Cosine ≥ 0.60 is a prototype setting. It does not certify an operating error rate.
- **Motion** uses the geometric test in [the verifier](../verify.py), with fixed boundaries. It has no learned liveness classifier.

The team chose the Community threshold of 5.499437332153321 for a 1% false-alarm target on calibration data. Higher means more synthetic. A raw logit is neither a probability nor a liveness measure. [Transfer and failure cases](../ATTACKS.md) show why the target need not hold elsewhere.

## Installation records

Use `python setup.py --models` to retrieve missing default files. It uses only the four model entries in the [historical Apple Silicon manifest](install-macos-arm64-cp311.txt) on all platforms. Other entries describe platform-specific wheels. Run `python setup.py --check` with Python 3.11 before launch. It checks package versions and constructs the offline models. Running setup without flags instead requires an existing compatible uv wheel cache.

[Runtime calibration](../results/development/locked.json) identifies the Community model and checksums. [Digest manifest](../results/validation/weights.json) identifies MTCNN and FaceNet files and a historical comparison model. The ordinary app's optional `DFA_DETECTOR=incumbent` requires a separately cached snapshot of `prithivMLmods/Deep-Fake-Detector-v2-Model` at the revision pinned in [detector_runtime.py](../detector_runtime.py). Its face-crop score uses a different cutoff of 0.5. No fallback is selected automatically. Leave Community and CPU selected for the demonstration.
