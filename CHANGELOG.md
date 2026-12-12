# Changelog

## December 12, 2026 — Part 3 final application

- Ran the attack evaluation and failure analysis. A real photo rotated toward the prompt passes the default roll challenge at 5 of 8 angles. [Attack evaluation](ATTACKS.md)
- Fixed the yaw measure so it is computed along the eye line. Rotating a flat photo no longer registers as a head turn (1 of 8 rotations passed before the fix, 0 of 8 after). The value is unchanged when the eyes are level.
- Added on-the-spot webcam enrollment to the home page, a repeatable full-pipeline attack runner, a live demo runbook and a rewritten README.

## December 7, 2026

- Post-submission compatibility improvement. Windows Server 2025 x64, Ubuntu 26.04 x86-64 and macOS 26 ARM64 each installed the shared Python 3.11 requirements, verified the models, ran CPU inference, served the application on localhost and passed all 20 transaction tests. The matrix remains available on GitHub Actions for future regressions. Physical webcam compatibility across platforms, Windows desktop editions, native Intel Macs and CUDA remain unverified. [Platform results](PLATFORMS.md) · [Hosted run](https://github.com/RickyShalo/deepfake-auth-/actions/runs/47774482774)

- Documented the verified Apple Silicon wheelhouse, model acquisition and first-time offline installation. [Installation](MODELS.md#offline-installation-on-apple-silicon)

## December 6, 2026

- Published the combined Functional Prototype on GitHub main and preserved its [permanent assignment revision](https://github.com/RickyShalo/deepfake-auth-/commit/d021122b29f5598d31155198814f1f610155a478).

- Finalized the combined Functional Prototype for the assignment. Reproduced both detector configurations and the six-scene demonstration, audited the rubric and prepared a separate private instructor brief. [Submission audit](SUBMISSION.md)

- Integrated live-first navigation, accessible native camera controls, one transaction-scoped template read and a shared verification outcome on a separate local branch. Added optional yaw and cross-frame research settings and verified default score parity. [Implementation and test record](INTEGRATION.md)

- Published the reviewed functional prototype to its own branch. Preserved the team’s main and the complete local implementation separately, then compared both fixed configurations. [Assignment and measurements](IMPLEMENTATION_COMPARISON.md)

- Added a consent-based trial checklist with explicit source/session units and motion-stage outcomes. Produced the shareable experimental demonstration, verified model citations and retained private participant evidence separately. [Assignment demonstration](MILESTONE.md)

- Integrated the locked whole-image detector as an experimental configuration, retained the incumbent fallback, upgraded camera capture to native-frame PNG, and added opt-in physical trial records and paired corruption evaluation. [Functional milestone](MILESTONE.md) · [Robustness](ROBUSTNESS.md)

- Added photo and camera login evidence, a generated-face demo and a randomized two-frame head-tilt challenge. Documented the still and slideshow controls and their limits.
- Prepared a redacted milestone locally and removed terminal identifiers from the current report and screenshots. The isolated rewrite candidate covers the earlier milestone. Subsequent evaluation work lives in the original local checkout. At that milestone publication awaited collaborator access.
- Centralized research documentation, preserved the private original report and moved the sanitized report under `docs/reports/`.
- Verified the 20,000 official test images against the bytes and labels of the historical mirror. Reproduced all 1,000 historical detector scores, completed paired detector measurements for the official test split, and compared two photo-verifier versions on the same 1,000 fixed-template claims. [Methods](METHODOLOGY.md) · [Results](RESULTS.md)

- Preserved the baseline and compared 21 pretrained and frozen-feature candidates across whole images and face crops. Locked the development choice before external scoring and recorded uncertainty, calibration, runtime, memory and preprocessing sensitivity. [Detector study](DETECTOR_RESULTS.md)

## November 22, 2026

- Recorded the initial FaceNet inference check, ViT whole-image benchmark, Flask enrollment and verification flow, and historical per-image outputs. [Milestone report](reports/Project3.pdf)
