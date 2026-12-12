# Deepfake Auth

**DSC 4354 · Final project · Phase 8**

A local Flask demonstration of three different questions. Does this face match the enrolled alias? Does the original image look synthetic? Did the person respond to the current movement prompt? The result page shows the first stopping stage, measured scores and skipped checks.

**Use this only as a supervised classroom prototype.** A replay can pass. A real person can be rejected. Keep it on loopback and use only consented inputs. Read the [privacy and security limits](docs/SECURITY.md) and [model terms](docs/ASSETS.md) first.

[Live demonstration](docs/PHASE8.md) · [Printable presenter sheet](docs/PHASE8_RUN.html) · [Part 3 rubric](docs/SUBMISSION.md) · [Attack results](ATTACKS.md) · [Research findings](docs/RESEARCH.md)

## Install and run

Clone the public repository and open the project folder.

```sh
git clone https://github.com/RickyShalo/deepfake-auth-.git
cd deepfake-auth-
```

Use 64-bit Python **3.11**. See [platform instructions](docs/PLATFORMS.md) for Windows Command Prompt, PowerShell alternatives, Linux and macOS.

**macOS and Linux**

```sh
python3.11 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows x64 and Linux x86-64 only** — select CPU PyTorch wheels before installing the other requirements.

```sh
python -m pip install --no-deps --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu -c requirements.txt torch torchvision
```

**All three platforms**

```sh
python -m pip install --only-binary=:all: -r requirements.txt
python -m pip check
python setup.py --models
python setup.py --check
python -B -m research.phase8 --check-login
python -B -m research.phase8
```

Open **http://127.0.0.1:5088/**. The first installation needs network access. The login models run locally after setup. If the optional observer is unavailable, login still works. No participant files, pretrained checkpoints or trained observer heads ship in this repository.

1. **Enroll** a new alphanumeric alias. Use the camera or upload photos. Keep one consenting person in view, capture at least three distinct photos and replace any poor thumbnails. Check the accepted count.
2. **Continue to live login.** Start upright, capture and follow the randomly chosen tilt prompt. The optional live eye-line guide helps with framing and direction. Only submitted frames determine the verdict.
3. **Read the evidence.** Both frames must pass the face count, synthetic screen and identity checks before motion can pass. A single-photo comparison skips the challenge. Display the first attempt and any retries separately.
4. Close the camera and stop the station with Ctrl-C. Normal shutdown removes the temporary enrollment directory. Leave trial recording unchecked.

For the ordinary application, stop the station and run `python -B app.py` at **http://127.0.0.1:5000/**. This mode **persists biometric templates** in `enrollments/` by default and has no preview routes.

## What to demonstrate

| Question | Running measurement | Important limitation |
| --- | --- | --- |
| Is there one usable face? | MTCNN confidence ≥ 0.95 for exactly one face | A localization failure provides no identity or synthesis verdict. |
| Does the frame look synthetic? | Community Forensics ViT-S on original RGB, reject at raw logit ≥ 5.499437332153321 | A compression study missed 62 of 64 synthetics at JPEG quality 60. |
| Does it match the alias? | FaceNet cosine ≥ 0.60 to a normalized mean template | Identity rejection cannot establish synthesis. |
| Did it respond? | One-use, 45-second challenge, starting roll within ±10° and directed change ≥ 12° | Five of eight flat-image rotations passed the default roll control. |

The [architecture](docs/ARCHITECTURE.md) describes the verifier, the eye-line correction in optional yaw mode, and the separate evidence paths. The [model guide](docs/MODELS.md) explains training sources, inputs, cutoffs and limitations. Show a successful live attempt, a same-person prerecorded fake, a same-person authentic recording and a wrong-person control. Report what actually happened.

## Research preview

With [separately authorized assets](docs/PHASE8.md#optional-research-setup), **Who’s here now?** replays an ordered camera sequence against three fresh references. It shows where the observer expected a face, what it measured and how much earlier evidence it retained. An ideal simulated Hadamard test compares the same 128-value SFace vectors with classical cosine. Change the shot count to see how measurement precision changes. No quantum hardware or research score participates in login.

A simple reset left fewer stale matches than the learned observer in a four-person constructed switch experiment. No fresh 1,000-person study was completed. See [aggregate evidence](docs/RESEARCH.md) and [offline implementation scope](docs/REPRODUCING.md).

## Verify the release

```sh
python -B research/platforms/check_cpu.py
python -B -m unittest research.platforms.test_devices research.platforms.test_rehearsal research.integration.test_transactions research.integration.test_pose research.integration.test_audit research.integration.test_explanation research.integration.test_reassessment research.phase8.test_web research.phase8.test_worker.Protocol research.phase8.test_quantum research.phase8.test_platform
python -B -m research.reassessment.overlap_check
```

The [compatibility workflow](.github/workflows/compatibility.yml) checks CPU builds on three operating systems. See [verification details](docs/REPRODUCING.md) for Node, Firefox and optional research checks. These checks use controlled inputs and cannot validate real webcam accuracy or certify security.

[Release changes](CHANGELOG.md) · [Demo sequence](DEMO.md) · [Security and private storage](docs/SECURITY.md)
