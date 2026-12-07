# Deepfake Auth

Deepfake Auth is a local Flask research prototype for face login. Community Forensics screens the whole image, MTCNN locates the face, and FaceNet compares it with the enrolled template. Live login adds a randomized head-tilt challenge. Original project by Jaedon, Raphael and Michael. [Functional Prototype submission and model citations](docs/SUBMISSION.md) · [42-second demo](demo/experimental-milestone.mp4)

## Run locally

Prepare Python 3.11, uv, the pinned wheel cache and the verified model files. External acquisition uses the project's independent, mount-free Lima guest. [Offline setup and weight locations](docs/MODELS.md#offline-installation)

```sh
python3 setup.py
source .venv/bin/activate
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python app.py
```

Open the localhost address. Enroll an alias with at least three distinct photos, then choose **Open live camera login**. **Photo login · testing only** checks a single image without liveness. Private trial recording is opt-in. [Architecture](docs/ARCHITECTURE.md) · [Privacy](docs/SECURITY.md) · [Trial workflow](docs/PHYSICAL_TRIALS.md)

## Verified results

The combined code accepted a separate repository probe (raw logit −5.862835, cosine 0.8055) and screened out three fixed StyleGAN images. A different generated portrait passed the detector and failed identity matching. All 20 archived functional transactions reproduced their decisions, scores and displayed messages. [Integration results](docs/INTEGRATION.md)

The detector flagged 26/989 real images on the independent external set (2.63%). At JPEG quality 80 it missed 209/500 synthetic diagnostic images. Physical presentation evidence is reported privately. The prototype has no production security validation. [Benchmark comparison](docs/IMPLEMENTATION_COMPARISON.md) · [Corruption study](docs/ROBUSTNESS.md) · [Limitations](docs/LIMITATIONS.md)

[Dataset provenance](docs/DATASETS.md) · [Evaluation methods](docs/METHODOLOGY.md) · [Historical baseline](docs/RESULTS.md) · [Research references](docs/references.md) · [Changelog](docs/CHANGELOG.md)
