# Limits of the evidence

- The official test split measures classification of FFHQ photographs and StyleGAN stills. Transfer to other generators, face swaps, compressed video, phone-camera recapture, or deployment traffic requires separate evidence.
- Both the historical 1,000-image test and the complete 20,000-image test draw from the same split. The smaller result is nested within the larger result. This split has already been observed by the project. Model-provider training overlap and calibration remain unknown.
- The dataset supplies image-source labels. Genuine user claims, multiple independent captures of the same known individual and verified demographics are unavailable in this evaluation. One fixed template can measure gate outcomes and computation, but cannot yield population-level biometric false-accept, false-reject or demographic performance estimates.
- A face-localization failure has no ViT score. Counting it as a synthetic classification would mix the localization rule with the classifier. Detector metrics on eligible crops and operational screen rejections are reported separately.
- In the original benchmark, reusing an enrollment photo provided a positive control. Its successful server challenge used simulated landmarks. The later assignment records fresh participant transactions in a private ledger.
- The original motion controls comprised three unchanged digital stills and one two-photo slideshow, each scored in both directions. Only the private trial ledger records physical presentations, actual media, shared sources and unavailable conditions. A head tilt alone supplies limited evidence of physical presence.
- CPU timings describe these sequential model calls, input sizes and software. HTTP upload, network delay, concurrent sessions and user capture time require separate measurement.

The operating points and all unfavorable outcomes are recorded in [Results](RESULTS.md). Thresholds stayed fixed throughout this evaluation.

The detector development study has evidence on curated, aligned faces, three reserved DiffusionFace sources and controlled pixel-processing changes. Unknown pretraining overlap, real-world camera rejection, face swaps, modern unrepresented generators and physical attacks remain material limits. [Detector study and deployment decision](DETECTOR_RESULTS.md)

The subsequent integration enables Community Forensics as an experimental prototype. Historical deployment decisions and performance estimates above refer to their original milestones. Current test evidence is in the [functional report](MILESTONE.md), [private trial procedure](PHYSICAL_TRIALS.md) and [corruption report](ROBUSTNESS.md).

## Remaining research objectives

- **Robustness-oriented calibration.** Characterize score drift on separately collected camera and compression development data. Preregister the operating point and evaluate a frozen calibration on a fresh independent set.
- **Augmentation.** Evaluate training-only variations representative of capture, lighting, blur and recompression. Keep clean and corrupted versions of each original in a single split. Compare both false-positive rates and synthetic misses at the locked cutoff.
- **Dedicated presentation-attack detection.** Evaluate a spoof-detection component on consented, labeled bona fide, print, display and moving-replay captures across devices. Measure presentation errors separately from synthetic-image classification and identity rejection.
- **Adversarial robustness.** Define a controlled, separately authorized evaluation with held-out subjects and devices and prespecified outcomes. The present corruption study and human-operated trials supply different evidence from an adaptive security evaluation.

These are future studies. The functional milestone retains the frozen models and decision rules.
