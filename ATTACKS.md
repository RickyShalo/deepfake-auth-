# Part 3 attack evaluation

Each login passes four gates in order: **one face (MTCNN) → synthetic-image screen (Community Forensics) → identity (FaceNet cosine ≥ 0.60) → liveness (two-frame head-movement challenge)**. An attack succeeds only if it gets through every gate. This page lists the attacks we ran, which gate stopped each one, and why some got through.

## Results at a glance

| # | Attack | What it tests | Result | Stopped by | Evidence |
|---|---|---|---|---|---|
| A0 | Same 64 fakes and 64 real faces, unmodified | Baseline | **Detected.** 64 / 64 fakes caught. 1 / 64 real faces flagged | Detector | [Corruption study](ROBUSTNESS.md) |
| A1 | StyleGAN face images, as generated | Deepfake detection | **Detected.** 9,964 / 10,000 caught (99.6%) | Detector | Official test split, [comparison](IMPLEMENTATION_COMPARISON.md) |
| A2 | Three StyleGAN probes against an enrolled user | Deepfake detection in the app | **Detected.** 3 / 3 rejected. Shown logit 13.16, reject at ≥ 5.50 | Detector | [Functional milestone](MILESTONE.md) |
| A3 | Faces from generators missing from our development data (DiffusionFace) | Generalization | **Mostly detected.** 877 / 985 caught, **108 missed (11%)** | Detector | [External set](DETECTOR_RESULTS.md) |
| A4 | Generated portrait the detector misses (logit −6.82) | Defense in depth | **Rejected,** but only by identity: it is a different face | Identity | [Submission](SUBMISSION.md) |
| A5 | Deepfake re-saved as JPEG (q85 → q60) | Compression laundering | **Gets through the detector.** Missed 7 / 64 at q85 and **62 / 64 at q60** | — | [Corruption study](ROBUSTNESS.md) |
| A6 | Deepfake shown on a screen and re-photographed (dim-capture simulation) | Recapture laundering | **Gets through the detector.** Missed 52 / 64 (medium) and **64 / 64 (strong)** | — | [Corruption study](ROBUSTNESS.md) |
| A7 | Deepfake sent through a messaging app (downscale + JPEG) | Sharing pipeline | **Gets through the detector.** Missed 57 / 64 (strong) | — | [Corruption study](ROBUSTNESS.md) |
| A8 | Pre-recorded real photo held still during the challenge | Liveness | **Rejected.** 6 / 6 still frames and 2 / 2 slideshow pairs failed motion. Our still-photo simulation agrees (0 / 2). Real left and right movements and both simulated tilts were accepted, as intended, so a recording that shows the movement can pass too | Liveness | [liveness_controls.csv](../results/liveness_controls.csv), [geometry-still.csv](../results/attacks/geometry-still.csv) |
| A9 | Real photo rotated toward the prompt (roll challenge) | Liveness bypass | **Gets through.** 5 / 8 rotation angles passed. Rotating ≥ 15° toward the prompt is enough | — | [geometry-still.csv](../results/attacks/geometry-still.csv) |
| A10 | Same rotated photo against the turn (yaw) challenge | Liveness bypass | **Before the fix:** 1 / 8 passed (35°). **After the fix:** 0 / 8 | Liveness (yaw) | [geometry-still.csv](../results/attacks/geometry-still.csv) |
| A11 | Flat photo swung left/right to fake a head turn (perspective) | Liveness bypass | **Rejected.** 0 / 4 angles passed roll or yaw | Liveness | [geometry-still.csv](../results/attacks/geometry-still.csv) |
| A12 | Real print, phone photo and video replay through the webcam | Physical spoofing | Single-frame and challenge routes run in the private trial station. The verdicts are on the private instructor brief | Liveness / detector | [Trial procedure](PHYSICAL_TRIALS.md) |
| A13 | Real photos of real people (false-alarm check) | Usability | **26 / 989 real images flagged** (2.63%) on the external set | — | [External set](DETECTOR_RESULTS.md) |

Every threshold was fixed before these attacks ran: detector logit ≥ 5.499437 rejects, cosine ≥ 0.60 accepts, roll starts within ±10° and must move ≥ 12° toward the prompt, yaw starts within ±0.15 and must move ≥ 0.25.

## Why some attacks got through

**Compression and recapture remove the evidence the detector depends on (A5–A7).** Community Forensics is a ViT-S trained on 2.7 million images from 4,803 generators. It reads the whole 384×384 frame and responds to tiny generator traces such as upsampling patterns, unnatural noise and frequency artifacts. JPEG quantization, blur, resampling and sensor noise wipe out those same traces. The median synthetic logit dropped from **12.75** on clean images to **−2.01** at JPEG q60, well under the 5.50 cutoff. The threshold was calibrated on clean images, so it does not hold up once an image is laundered.

**New generators (A3).** Most of the training generators are Stable Diffusion variants. Diffusion face models outside that family were missed 11% of the time.

**The roll challenge checks an angle, not a head (A9).** Roll is the angle of the line between the eyes. When someone rotates a flat print or phone, that line rotates exactly as it would in a real head tilt. The prompt appears on screen before the response frame is captured, so the attacker simply rotates the print toward it. Two snapshots cannot reveal depth or continuous presence.

**A bug in the yaw measure (A10), now fixed.** Yaw is how far the nose sits from the midpoint between the eyes. The original code measured that along the image's x-axis, so rotating a photo 35° in its own plane read as a 0.31 "head turn" and passed. We now measure along the eye line. Rotating a flat picture adds no turn, while a real 3D head still produces one. The value is unchanged when the eyes are level ([face_utils.py](../face_utils.py)).

**The detector is not a spoof detector.** A photo or video of a real person is a real image, so it passes the deepfake screen by design. Only the liveness gate can stop it. A video replay contains real 3D motion. A clip that happens to move the right way passes a blind attempt about half the time, and an attacker who scrubs the clip within the 45-second window can pass every time.

**Identity is a backstop, not a defense against deepfakes.** A4 failed only because the generated face looked like someone else. A face-swap of the enrolled user that slips past the detector would match on identity.

## What we changed, and what remains

- **Fixed:** yaw is now measured along the eye line, so the turn challenge rejected every flat-photo rotation and swing we simulated (0 / 12).
- **Added:** on-the-spot webcam enrollment and a repeatable attack runner ([run_attacks.py](../research/attacks/run_attacks.py)).
- **Demo setting:** the live demo and presentation use the default tilt (roll) check. `DFA_CHALLENGE_MODE=yaw` is available and resists flat-photo manipulation better, but no participant trial has compared it with tilt yet.
- **Open:** a dedicated presentation-attack (PAD) model for screens and prints, multiple random prompts captured as continuous video, compression-augmented detector calibration, and depth or active-light cues.

## Reproduce

Still-photo liveness attacks need only MTCNN, so they run without the detector, a camera or participant data. The image used is the repository's generated portrait.

```sh
python research/attacks/geometry_attacks.py demo/rejected_fake.png --output results/attacks/geometry-still.csv
```

Full-pipeline attacks against a real enrolled person (detector + identity + liveness). Keep the media in the git-ignored `attacks/` folder:

```sh
python research/attacks/run_attacks.py --alias <enrolled alias> --genuine attacks/fresh.jpg \
    --fake attacks/deepfake.png [--manifest attacks/manifest.csv] [--gesture yaw]
```

It writes `results/attacks/attack-results.csv` containing scores and verdicts only, with no names, images or templates.
