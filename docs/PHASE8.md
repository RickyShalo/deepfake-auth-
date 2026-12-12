# Phase 8 · Supervised classroom station

[Presenter sheet](PHASE8_RUN.html) · [Installation](../README.md) · [Model permissions](ASSETS.md) · [Architecture](ARCHITECTURE.md) · [Research findings](RESEARCH.md)

**Use live login for the graded demonstration.** The optional “Who’s here now?” replay and its quantum simulation cannot accept, reject or replace a login. The public release omits the observer weights and all participant recordings.

## Start with login

Follow the README for your platform. Activate the Python 3.11 environment, prepare the login models and run these from the project root.

```sh
python -B -m research.phase8 --check-login
python -B -m research.phase8
```

The check loads the login models and renders local pages without opening a camera. Resolve any login error before launching. Open `http://127.0.0.1:5088/`. Use `--port 5089` if necessary. Keep the server on loopback. The station uses CPU, Community Forensics, a tilt challenge and a fresh temporary enrollment directory. Missing preview assets produce **Observer unavailable**. Continue with login and skip the replay.

Obtain consent for capture, temporary storage, display and any recordings. Use an alias, keep trial saving off and avoid projecting logs. Keep the same server running for all attempts. To finish, clear the preview, close camera views and press Ctrl-C. Normal exit removes temporary accounts. Forced termination can leave files behind. To return to the ordinary app, run `python -B app.py` after stopping the station. Its enrollment storage is separate and persistent.

## Demonstrate the decision

1. **Enroll on the spot.** Choose a new alias. Take a front view and two slight turns with **Start camera**, or upload three distinct consented photos. Remove poor thumbnails and replace them. Show at least three accepted images and choose **Continue to live login**.
2. **Follow the prompt.** Start upright, capture, then tilt toward the indicated edge. The optional **Live guide** sends reduced images to the local server. Align the white eye line with the dashed target. Green means ready to capture. The guide aims for 18° from the starting pose. Manual capture still works without tracking. Only the submitted images decide the result. Cancel interrupted prompts and start a fresh one.
3. **Use the same alias and live camera route** for both prerecorded presentations depicting the enrollee. Show an authorized synthetic recording, then an authentic recording. Rehearse a different consenting person as a control. A single uploaded test photo skips motion.
4. **Report the first outcome and every retry.** State the medium, each available score and cutoff, requested direction, measured change if reached, first stopping stage and skipped checks. A synthetic frame that passes screening is a screen miss even if identity fails. Only a motion rejection after both frames pass screening and identity demonstrates the challenge stopping a replay. Report any accepted replay.

### What the login checks

| Stage | Input and decision |
| --- | --- |
| Localization | MTCNN requires one usable face at confidence ≥ 0.95. Missing evidence can stop an attempt before either score. |
| Synthetic screen | Pretrained Community Forensics ViT-S sees original RGB, resized to a 440-pixel short side and cropped to 384 × 384. A raw logit ≥ 5.499437332153321 stops the attempt. The team calibrated this for a 1% development false-alarm target. The study used about 2.7 million generated images from 4,803 models and a comparable number of real images. Texture and background may matter. The score cannot identify its cause. |
| Identity | A FaceNet-style InceptionResnetV1 pretrained on VGGFace2 maps a standardized 160 × 160 face to 512 values. Enrollment normalizes the mean of accepted embeddings. Each frame requires cosine ≥ 0.60, a prototype choice. |
| Prompt response | Both frames must clear the checks above. The one-use, session-bound prompt lasts 45 seconds. Starting roll must be within ±10° and change by ≥ 12° in the requested direction. Two images cannot prove continuous presence. |

## Optional research setup

Only proceed with authorized assets. In the activated environment install the native wheel on the target computer. Keep the library separate from login.

```sh
python -m pip install --no-deps --only-binary=:all: --target .runtime/phase6/lib opencv-python-headless==4.11.0.86
```

| Local directory | Required files |
| --- | --- |
| `.runtime/phase7/models/` | `face_detection_yunet_2023mar.onnx`, `face_recognition_sface_2021dec.onnx` |
| `.runtime/phase7_time/` | `config.json`, `final-integrated-17.pt`, `final-integrated-41.pt`, `final-integrated-83.pt` |

The worker checks the six file digests and the OpenCV version. Run the observer check, then the combined check. Restart the station after changes. Do not replace the trained heads or change pins to bypass a failure.

```sh
python -B -m research.phase8 --check-observer
python -B -m research.phase8 --check
```

### Who’s here now?

Open the preview, confirm consent and start the camera. Take **three fresh references** of one person. Choose **Record 6 seconds**. Stay in view, step away and return following the cues. Use **Stop & review** to end early or **Cancel** to discard. Clear and repeat with another consenting person entering, then with nobody returning. Use fresh references each time.

The browser schedules up to 26 slots 240 ms apart. It sends one bounded sequence to a temporary worker after capture. The observer predicts before reading each new measurement. Scrub the replay to compare earlier matches, usable evidence now and the current answer. A missing slot, duplicate, multiple faces or failed measurement cannot support a fresh match. A mismatch cannot identify a newcomer. Compare predicted and measured face centers. Retention weights past evidence. Neither retention nor the experimental score is a probability of identity or liveness.

Pretrained YuNet locates faces. SFace encodes a 112 × 112 view into 128 values. The team trained three small heads on FRMDB and VidTIMIT development observations. The integrated cutoff is −0.8084259033203124. Current-only cosine uses 0.30698266625404363. Simple reset uses 0.2824180126190186 and discards earlier views when consecutive usable embeddings have cosine below 0.36. These are separate scales calibrated for a specific return condition. Applying them across a webcam sequence is exploratory. See the [limitations and stale matches](RESEARCH.md).

Only measurements are replayed. The browser receives no embeddings. The replay clears after two minutes or on leaving the tab. Keep all media, templates, weights and private results out of Git.

### Simulated Hadamard test

Select a usable slot. Expand **Cosine and the Hadamard test**. Compare the current unit SFace vector with the normalized sum of the three unit references. Seven data qubits represent 128 real amplitudes. One auxiliary qubit gives zero with probability p = ‖a + b‖² / 4. The simulated signed similarity 2p − 1 equals the classical dot product in exact arithmetic. The display includes the absolute difference.

Select 16 measurements and press **Sample again**. Repeat at 4,096. With K zeros in n independent draws, the orange estimate is 2K/n − 1. The band spans one standard error on each side, 2√(p(1 − p)/n). Increasing the count 256-fold reduces this error scale 16-fold, though an individual draw can be farther away. The exact scores stay fixed. This local simulation measures arithmetic precision only. It uses no quantum hardware and supplies no new identity evidence.
