# Deepfake Auth

A local Flask web app for face login that rejects deepfakes and replayed photos. It was built for DSC 4354 Project 3 by Jaedon, Raphael and Michael.

**Pipeline:** browser camera or upload → **MTCNN** finds exactly one face → **Community Forensics** checks whether the whole image is AI-generated → **FaceNet** compares the face with the enrolled template → a **random head-movement challenge** confirms a live person. Every gate shows its score and threshold on the result page.

[Attack evaluation](docs/ATTACKS.md) · [Live demo runbook](docs/DEMO.md) · [Architecture](docs/ARCHITECTURE.md) · [Models](docs/MODELS.md) · [Limitations](docs/LIMITATIONS.md)

## Install and run

Use **Python 3.11** in a fresh checkout.

```sh
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python setup.py --models             # downloads 4 public model files, verifies SHA-256
python setup.py --check              # confirms everything loads offline
python app.py
```

Open **http://127.0.0.1:5000/**. The app runs offline and on CPU after setup. For CPU-only PyTorch wheels on Windows or Linux, see [Platforms](docs/PLATFORMS.md). The camera works only on `localhost` or HTTPS.

## Use it

1. **Enroll.** Type a new alias and either upload 3 or more clear photos or press **Use camera** and capture them. Each photo must pass the deepfake screen. The FaceNet embeddings are averaged into one 512-d template saved to `enrollments/<alias>.pt`.
2. **Live login.** Choose **Open live camera login**, capture a starting frame, follow the random left/right prompt and capture again. Both frames must pass every gate.
3. **Photo login · testing only.** Checks one uploaded image without liveness. Use it to test the detector and identity gates directly.

## Models and thresholds

| Gate | Model | Input | Decision |
|---|---|---|---|
| Face | MTCNN (Zhang et al. 2016) | Full frame | Exactly one face at confidence ≥ 0.95 |
| Deepfake screen | Community Forensics ViT-S (Park & Owens, CVPR 2025), trained on 2.7M images from 4,803 generators | Whole RGB frame → 384×384 crop, CLIP normalization | Reject at raw logit **≥ 5.499** (fixed for 1% real false positives on calibration data) |
| Identity | FaceNet InceptionResnetV1, VGGFace2 weights | 160×160 aligned face → 512-d embedding | Cosine to template **≥ 0.60** |
| Liveness (default: head tilt, `roll`) | MTCNN eye landmarks | Two frames bound to a one-use, 45 s challenge | Start within ±10° and tilt ≥ 12° toward the prompt |
| Liveness (optional turn, `yaw`) | MTCNN eye and nose landmarks | Same | Start within ±0.15, turn ≥ 0.25 toward the prompt |

Settings (set before launch): `DFA_CHALLENGE_MODE=roll|yaw`, `DFA_CROSS_FRAME_IDENTITY=0|1`, `DFA_DETECTOR=community|incumbent`, `DFA_ENROLL_DIR=<folder>`, `DFA_DEVICE=cpu|mps|cuda|auto`.

## Attack results (Part 3)

| Attack | Result |
|---|---|
| Same 64 fakes, unmodified | Caught 64 / 64. 1 / 64 real faces flagged |
| StyleGAN deepfakes, as generated | Caught 9,964 / 10,000. All 3 in-app probes rejected |
| Unseen diffusion generators | Caught 877 / 985 (11% missed) |
| Deepfake re-saved as JPEG q60 / re-photographed off a screen | **Missed 62 / 64 and 64 / 64.** Compression erases the generator traces |
| Real photo held still / two-photo slideshow | Rejected by liveness (8 / 8) |
| Real photo rotated toward the prompt (roll) | **Passed 5 / 8 angles,** a known bypass |
| Same rotation against yaw, after our eye-line fix | Rejected 12 / 12 flat-photo manipulations |
| Real images flagged as fake | 26 / 989 (2.63%) |

Full table, failure analysis and reproduction commands are in [docs/ATTACKS.md](docs/ATTACKS.md). Run the suite against your own enrolled user with `python research/attacks/run_attacks.py --help`.

## Repository layout

```
app.py              Flask routes: enroll, photo login, live challenge
verify.py           One authentication path for all gates
enroll.py           Template creation
face_utils.py       MTCNN, FaceNet, roll and yaw measures
detector_runtime.py Community Forensics loader, digest checks, threshold
templates/, statics/ Web interface and camera controllers
research/attacks/   Part 3 attack scripts
results/            Benchmark, robustness and attack outputs (scores only)
docs/               Methods, models, attacks, demo, limitations
```

## Privacy

No raw biometric data is in this repository. `enrollments/`, `attacks/`, `samples/`, `.runtime/` and `results/private-trials/` are git-ignored. Templates are written with owner-only permissions. Trial logs keep scores only, never names or images. Delete `enrollments/` to remove all enrolled users. [Security notes](docs/SECURITY.md)

## Limitations

This is a research prototype, not production authentication. The detector is weak against compressed or recaptured images, two-frame liveness can be beaten by an adaptive video replay, and there is no dedicated presentation-attack model. The presentation also describes a next version using YuNet + SFace, tested separately on recordings. That version is not part of this repository: the app here runs MTCNN + FaceNet. [Details](docs/LIMITATIONS.md) · [Changelog](docs/CHANGELOG.md) · [References](docs/references.md)
