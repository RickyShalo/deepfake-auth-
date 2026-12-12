# Live demonstration runbook (about 3 minutes)

Rubric items: on-the-spot enrollment and login (5), pre-recorded **fake** rejected (5), pre-recorded **real** rejected (5).

## Before class

1. Run `python setup.py --check`, then launch with a clean enrollment folder so the new person is enrolled live:
   ```sh
   DFA_ENROLL_DIR=.runtime/demo-enrollments HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python app.py
   ```
2. Pick the volunteer to enroll (a teammate works). With their consent, prepare these and keep them on a phone **and** as files in the ignored `attacks/` folder:
   - **Fake:** a deepfake or face-swap still or video of that person.
   - **Real:** an ordinary photo of them plus a short selfie video of them looking straight ahead.
3. Open `http://127.0.0.1:5000/`, allow camera permission once, and check the lighting. Faces need to be evenly lit, one per frame.
4. Rehearse once. A first live tilt or turn is sometimes too small, so rehearsal shows how far to move.

## On stage

One of us runs the app, one presents the two recordings, and one reads the scores aloud: the match score against the 0.60 cutoff, the deepfake score against 5.4994, and the tilt.

| Step | Do this | Point at on screen |
|---|---|---|
| 1. Enroll live | Home → Enroll → type a new alias → **Use camera** → capture 3–4 photos, moving slightly between them → **Enroll** | Per-photo detector logit vs. the 5.50 threshold. "Enrolled … using N photos" |
| 2. Log in live | **Open live camera login** → alias → **Start camera** → capture the start frame → follow the random prompt → capture | "Challenge passed". Both frames' logits, cosine vs. 0.60, measured tilt or turn |
| 3. Fake rejected (deepfake) | **Photo login · testing only** → same alias → upload the deepfake file | "Rejected: photo looks like a deepfake." Logit above 5.50 |
| 4. Fake through the camera | Camera login → hold the phone with the deepfake still or video to the webcam and try the prompt | Rejected by motion. Say aloud that liveness caught it, not the detector |
| 5. Real rejected (liveness) | Camera login → hold the phone showing the real photo, or play the selfie video, keeping it still | "Challenge failed: …". The detector passed it because it is a real image, and liveness rejected it |

**Why step 3 uses upload:** a deepfake re-photographed off a screen loses the traces the detector needs (attack A6). Submitting it digitally demonstrates the detector itself. Step 4 then shows the full system still rejects it through the camera.

**If something goes wrong:** if a genuine login fails on motion, retry with a bigger movement. That is the false-reject trade-off. Never rotate the phone in step 5: rotating a still photo toward the prompt is the roll bypass we report (A9).

After the demo, delete `.runtime/demo-enrollments/` and the files in `attacks/`.
