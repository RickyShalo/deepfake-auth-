# Deepfake Auth

Deepfake Auth is a local Flask research prototype for face login. Community Forensics screens the whole image, MTCNN locates the face, and FaceNet compares it with the enrolled template. Live login adds a randomized head-tilt challenge. Original project by Jaedon, Raphael and Michael. [Functional Prototype submission and model citations](docs/SUBMISSION.md) · [42-second demo](demo/experimental-milestone.mp4)

## Install and run

Use Python 3.11 in a fresh checkout. On macOS or Linux, run `python3.11 -m venv .venv` and `source .venv/bin/activate`. In Windows Command Prompt, run `py -3.11 -m venv .venv` and `.venv\Scripts\activate.bat`.

Run the same four commands in the activated environment on all three systems.

```sh
python -m pip install -r requirements.txt
python setup.py --models
python setup.py --check
python app.py
```

For the CPU-only PyTorch builds tested on Windows and x86-64 Linux, use the [optional CPU wheel command](docs/PLATFORMS.md) before the pip install. The first two setup commands download packages and four public model files. The model step verifies SHA-256 and reuses valid files. The application subsequently runs offline and defaults to CPU. For this project's private workstation, use the [isolated acquisition and offline installation procedure](docs/MODELS.md#offline-installation-on-apple-silicon). [Platform test results](docs/PLATFORMS.md)

Open `http://127.0.0.1:5000/`. Enroll an alias with at least three distinct photographs, then choose **Open live camera login**. **Photo login · testing only** checks one image without liveness. The published demonstration plays directly. Recreating its exact scores requires the original private enrollment and probe images. [Architecture](docs/ARCHITECTURE.md) · [Privacy](docs/SECURITY.md) · [Trial workflow](docs/PHYSICAL_TRIALS.md)

## Verified results

The combined code accepted a separate archived probe (raw logit −5.862835, cosine 0.8055) and screened out three fixed StyleGAN images. A different generated portrait passed the detector and failed identity matching. All 20 archived functional transactions reproduced their decisions, scores and displayed messages. [Integration results](docs/INTEGRATION.md)

The detector flagged 26/989 real images on the independent external set (2.63%). At JPEG quality 80 it missed 209/500 synthetic diagnostic images. Physical presentation evidence is reported privately. The prototype has no production security validation. [Benchmark comparison](docs/IMPLEMENTATION_COMPARISON.md) · [Corruption study](docs/ROBUSTNESS.md) · [Limitations](docs/LIMITATIONS.md)

[Dataset provenance](docs/DATASETS.md) · [Evaluation methods](docs/METHODOLOGY.md) · [Historical baseline](docs/RESULTS.md) · [Research references](docs/references.md) · [Changelog](docs/CHANGELOG.md)
