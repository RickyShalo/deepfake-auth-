# Deepfake Auth architecture

## Design direction

Recognize a person across views, track movement, and check a prediction against a new observation. Preserve the original RGB frame so changes intended to stabilize identity cannot erase evidence needed by a separate forensic screen. Treat identity, synthesis, response to a fresh prompt and the sufficiency of evidence as different questions.

For example, a person steps away after an earlier match. A forecast can say where a face might reappear. Without a usable new measurement, the system cannot report a fresh match. If another person enters, a mismatch gives no name for that person.

## Running prototype

```text
Enrollment photos → one usable face per photo → original RGB screen
                  → FaceNet → normalized mean of ≥3 accepted embeddings
                  → new local template, exclusive creation

Browser guide → reduced JPEG → eye line, center, scale, turn → visual hints only

Alias + submitted frame → one face → original RGB screen → FaceNet vs template
Live login              → repeat the frame checks on the response
                        → optional pair check → prompted movement
                        → verdict + reached measurements + first failure

Separate preview → fresh references + recorded sequence → temporary worker
                 → YuNet / SFace → prediction, measurement, retention, replay
                                 → simulated overlap on usable measurements
```

[App routes](../app.py) bind the prompt to the browser session, claimed alias, starting-frame SHA-256, random direction and monotonic expiry. Finishing consumes the pending challenge, even on a failed submission. A retry needs a new start. The guide can drop a busy measurement without changing the submitted images. The [verifier](../verify.py) evaluates each reached frame. [Explanations](../explanation.py) read its outcome.

The default movement is roll. The ordinary app also supports `DFA_CHALLENGE_MODE=yaw`. Let **e** be the vector from the left eye landmark to the right, and **n** the nose displacement from the eye midpoint. Yaw proxy = (**n** · **e**) / ‖**e**‖². It is invariant to jointly rotating those landmarks in the image. Starting magnitude must be ≤ 0.15 and the directed change ≥ 0.25. This proxy does not recover a three-dimensional head angle. The optional `DFA_CROSS_FRAME_IDENTITY=1` adds a frame-to-frame cosine minimum of 0.50. The classroom launcher pins roll and leaves that optional check off.

## Phase 7 observer in Phase 8

The [preview routes](../research/phase8/web.py) give one browser a short-lived attempt with a separate cookie. The [worker](../research/phase8/worker.py) checks the local bundle and calls [observe](../research/phase7/rgb.py) on RGB uint8 references and ordered callbacks. The [temporal model](../research/phase7_time/model.py) issues an expectation before consuming the next callback. Current measurements can change how much past evidence survives. Gaps remain gaps. No reference is updated from a claimed match.

A sequence holds at most 26 positions 240 ms apart. The replay reports actual timing, past support, current availability and the current decision. Position and retention are diagnostics. The comparison uses the same measured rows for current-only scoring and simple reset. This is prerecorded replay, with no validated webcam operating point. See [the experiment and its counterexamples](RESEARCH.md).

## Optional quantum comparison

The [simulation](../research/phase8/quantum.py) normalizes the three unit SFace references' sum and the current observation. The two real unit vectors **a**, **b** each have 128 entries. Seven data qubits and one auxiliary qubit suffice for the ideal branch calculation. After the auxiliary Hadamard, the zero branch is (**a** + **b**) / 2. Its squared norm p gives 2p − 1 = **a** · **b**. The finite-shot estimator has standard error 2√(p(1−p)/n). At fixed p, quadrupling shots halves the error scale.

The [standalone arithmetic control](../research/reassessment/overlap_check.py) uses fabricated 512-dimensional vectors, equivalent to nine data qubits plus one auxiliary. Neither calculation loads FaceNet identities into hardware. State preparation, hardware noise and speedup are outside the experiment. Finite precision alone can move a value across a threshold. Only the classical verifier decides login.
