# Deepfake-aware face login

This local Flask research prototype enrolls a face and verifies photo or camera submissions. Experimental Community Forensics screens the whole RGB frame. MTCNN localizes a face for FaceNet identity matching, and camera login adds a randomized head-tilt challenge. [Current 42-second demo](demo/experimental-milestone.mp4) · [Architecture](docs/ARCHITECTURE.md)

## Run locally

Start with a local Python 3.11 interpreter, uv, the pinned wheel cache and the verified model files. Use the [offline acquisition and placement instructions](docs/MODELS.md#verified-local-experimental-weights). Public downloads belong in the dedicated Lima guest. [Isolation and privacy](docs/SECURITY.md)

```sh
python3 setup.py
source .venv/bin/activate
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python app.py
```

Open the localhost address printed by Flask. Enroll an alias with three distinct photos, then choose **Open live camera login**. The default prompt asks for a head tilt. **Photo login · testing only** checks one image without liveness. Run `python setup.py --check` in the active environment to verify readiness again. The [participant workflow](docs/PHYSICAL_TRIALS.md) covers opt-in recording and the demo.

This local integration candidate reproduces the published prototype’s scores and decisions on the fixed functional controls. The historical crop detector, optional yaw challenge and cross-frame identity check are available through [research settings and regression results](docs/INTEGRATION.md). The linked video shows the published milestone.

## Verified results

The experimental prototype enrolled all three repository photos, accepted the separate repository probe (raw logit −5.862835, cosine 0.8055), and screened out three fixed StyleGAN inputs. A generated portrait passed the detector and was rejected by FaceNet. Source identity and fresh participant evidence require separate checks. [Functional results](docs/MILESTONE.md) · [Private physical-trial workflow](docs/PHYSICAL_TRIALS.md)

The locked model detected 99.71% of synthetic Kaggle comparison faces at 1.05% real false positives. On independent DiffusionFace data, it flagged 26/989 real images (2.63%) and detected 488/488 ADM and 389/497 Stable Diffusion 2.1 faces. JPEG quality 80 reduced detection to 291/500 on a fixed diagnostic sample. These results support experimental use. Pretraining overlap and resistance to other attack types remain unresolved. [Detector comparison](docs/DETECTOR_RESULTS.md) · [Paired corruption evaluation](docs/ROBUSTNESS.md) · [Limitations](docs/LIMITATIONS.md)

The preserved incumbent reproduced the original 1,000-image benchmark at 51.6% accuracy. [Historical results](docs/RESULTS.md) · [Evaluation protocol](docs/METHODOLOGY.md)

[Demo and submission checklist](docs/SUBMISSION.md) · [Datasets](docs/DATASETS.md) · [Changelog](docs/CHANGELOG.md) · [References](docs/references.md) · [Sanitized team report](docs/reports/Project3.pdf)

See the [implementation comparison and assignment checklist](docs/IMPLEMENTATION_COMPARISON.md). The public branch omits identifiable fixture photographs, templates and the earlier face-containing demonstration. Locally authorized fixture copies are required for exact identity-control and demo regeneration. The benchmark scripts and non-identifying outputs remain available.

Original project by Jaedon, Raphael and Michael. The combined candidate incorporates the team’s live-first navigation and optional head-turn and frame-pair checks. [Contribution history](docs/INTEGRATION.md#contributions)
