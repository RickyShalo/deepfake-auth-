# Deepfake-Aware Face Login (Cybersecurity Project 3)

A face login system that combines:

1. **Face verification:** FaceNet embeddings + cosine similarity against an enrolled template
2. **Deepfake detection:** Deep-Fake-Detector-v2 rejects synthetic faces
3. **Liveness challenge:** a random head turn with a one-time token that blocks photo (Level 1) and replay (Level 2) attacks

## Models used

| Purpose | Model | Source |
|---|---|---|
| Face detection + alignment | MTCNN | facenet-pytorch [2], Zhang et al. 2016 [6] |
| Face verification | InceptionResnetV1 (FaceNet), VGGFace2 weights | Schroff et al. 2015 [1]; VGGFace2 [7]; facenet-pytorch [2] |
| Deepfake detection | `prithivMLmods/Deep-Fake-Detector-v2-Model` (ViT) | https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model [3]; Dosovitskiy et al. 2021 [4] |

Both pretrained models download automatically the first time you run `setup.py`. The deepfake detector comes from HuggingFace, so the machine needs internet access the first time.

## Setup

```
python setup.py
```

This installs Python 3.11 and the dependencies into `.venv/`, then downloads both models.

## Run the web app

```
.venv/bin/python app.py          # Windows: .venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:5000

- **Enroll:** a name plus at least 3 photos. Photos the detector flags as deepfakes are skipped. The FaceNet embeddings are averaged into `enrollments/<name>.pt`.
- **Live Login (webcam):** look straight at the camera, then turn your head the way the page asks. The server checks:
  1. the one-time challenge token (single use, expires after 60 s, tied to that user)
  2. the first frame is looking straight (|yaw| ≤ 0.15)
  3. the head turned the **requested** direction (yaw change ≥ 0.25)
  4. both frames show the same person (cosine ≥ 0.5)
  5. neither frame is flagged as a deepfake (score < 0.7)
  6. the face matches the enrolled template (cosine ≥ 0.6)
- **Photo Login (testing only):** one uploaded photo with no liveness check. We kept it so we can compare attacks with and without liveness.

Every result page shows the real scores.

## How the liveness check works

MTCNN gives five facial landmarks. Yaw is measured as the horizontal distance from the nose to the midpoint between the eyes, divided by the distance between the eyes. It is about 0 when you face the camera and grows as you turn your head.

- **Photo attack (Level 1):** a printed or on-screen photo is flat. Tilting or moving it keeps the nose in the same place between the eyes, so the turn never reaches the threshold.
- **Replay attack (Level 2):** the direction is random per attempt, and each token can be used only once and expires. Replaying a captured login request fails, and so does a recorded video that turns the wrong way.

## Attack tests (Level 1 and Level 2)

```
.venv/bin/python attack_tests.py --user <enrolled name>
```

Put test images in `attacks/` (this folder is git-ignored because it contains faces). The easiest way is the capture page at http://127.0.0.1:5000/capture, which saves unmirrored webcam frames with the right names:

```
attacks/genuine/straight.jpg, left.jpg, right.jpg   real webcam frames of the user
attacks/photo/*.jpg        webcam shots of a printed photo or phone screen
attacks/replay/straight.jpg, left.jpg, right.jpg    webcam shots of a phone playing a recorded video
attacks/impostor/*.jpg     someone else
attacks/deepfake/*.jpg     synthetic faces (or uses datasets/selected/fake)
```

The script also runs a digital photo-attack simulation (perspective tilt, blur, JPEG) on `samples/*.png`. Results go to `results/attack_results.csv` and `results/attack_summary.md`.

## Other scripts

- `test_models.py`: inference test of both models on `samples/enroll.png` and `samples/probe.png`
- `extract_samples.py` and `evaluate_dataset.py`: 1,000-image benchmark of the deepfake detector (results in `results/`)
- `enroll.py` and `verify.py`: command-line enrollment and photo login

## Thresholds

The thresholds are in `face_utils.py` and `liveness.py`. They are starting values and still need tuning.

The deepfake threshold was raised from 0.5 to 0.7. At 0.5 the detector flagged real faces: our 1,000-image benchmark showed a 55% false-positive rate. The tradeoff is that some deepfakes scoring between 0.5 and 0.7 now get through.

## References

[1] F. Schroff, D. Kalenichenko, J. Philbin, "FaceNet: A Unified Embedding for Face Recognition and Clustering," CVPR 2015.

[2] T. Esler, facenet-pytorch, https://github.com/timesler/facenet-pytorch

[3] prithivMLmods, Deep-Fake-Detector-v2-Model, https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model

[4] A. Dosovitskiy et al., "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale," ICLR 2021.

[5] xhlulu, "140k Real and Fake Faces," Kaggle, 2020.

[6] K. Zhang, Z. Zhang, Z. Li, Y. Qiao, "Joint Face Detection and Alignment Using Multitask Cascaded Convolutional Networks," IEEE SPL 2016.

[7] Q. Cao et al., "VGGFace2: A Dataset for Recognising Faces across Pose and Age," FG 2018.
