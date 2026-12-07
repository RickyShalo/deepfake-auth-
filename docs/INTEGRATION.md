# Combined prototype review

The candidate uses the published prototype’s authentication path with main’s live-first navigation and two independently selectable research checks. Default live login still uses the randomized head tilt. In paired digital controls, both detectors reproduced the published login decisions, frame measurements and displayed scores. A participant comparison of the new gestures remains open.

## Contributions

The project credits Jaedon, Raphael and Michael. The parent of this local integration is the published functional prototype at `4c5131c46617d809ab66fe245da5a3d43afb4bb7`. The team’s main at `903da334a1799de0812e2bb3bc7fd757cbfaf8aa` supplied the live-versus-photo navigation, the nose-to-eye yaw measurement and the 0.50 frame-pair criterion. Those ideas were adapted to the existing session-bound transaction. All prior experiment files, per-image outputs and demonstration media retain their published bytes. [Main navigation](https://github.com/RickyShalo/deepfake-auth-/blob/903da334a1799de0812e2bb3bc7fd757cbfaf8aa/templates/index.html) · [Main gesture and pair rule](https://github.com/RickyShalo/deepfake-auth-/blob/903da334a1799de0812e2bb3bc7fd757cbfaf8aa/liveness.py) · [Approved comparison and plan](INTEGRATION_PLAN.md)

## Application changes

| Area | Behavior in the candidate |
|---|---|
| Navigation and accessibility | Live login is the primary action. Both uploaded and camera photo tests say they have no liveness check. Forms have associated labels, visible focus indicators, a mobile viewport, a wrapping grid and announced camera status. Operators can capture manually or choose a three-second pose timer. |
| Camera | One controller requests ideal 1920×1080 video with audio off, displays the negotiated resolution and encodes the native frame in PNG. Cancel clears files, releases tracks and invalidates a known challenge. A late permission, encoder or prompt response cannot complete a canceled attempt in the client. Reopening after an error restores the controls. |
| Verification | The same function serves both login routes. The first frame that passes screening triggers one restricted template read. Each qualifying frame is screened independently and compared directly to that template. The optional pair check reuses the two embeddings. |
| Result and recording | Both consumers receive the same structured outcome, including incomplete measurements and the actual rejection reason. The recorder retains only opted-in scalar measurements and transaction metadata. The private ledger shows the active research settings. The assignment checklist counts legacy/default roll separately. |
| Installation | A single offline entry point creates or reuses a Python 3.11 environment, installs the pinned wheels from cache and verifies identity and detector weights. No new model, dependency or framework is required. [Setup and cache locations](MODELS.md#offline-installation) |

## Research settings

Set these environment variables **before launching the Flask process**. The server fixes the selected configuration when it issues each prompt.

| Setting | Default | Optional behavior |
|---|---|---|
| `DFA_CHALLENGE_MODE` | `roll` | `yaw` uses the horizontal nose displacement from the eye midpoint divided by inter-eye distance. Start within ±0.15. Directed change must be ≥0.25. The prompt uses the participant’s own left/right on the unmirrored stream. Roll uses the preview edge, a neutral limit of 10° and a directed change of at least 12°. |
| `DFA_CROSS_FRAME_IDENTITY` | `0` | `1` adds a cosine ≥0.50 requirement between the two accepted frame embeddings. In both settings, each frame must independently reach ≥0.60 against the enrolled template. |
| `DFA_DETECTOR` | `community` | `incumbent` runs the pinned crop-based fallback. The experimental default screens the full original image at its locked raw-logit threshold. [Model rules](MODELS.md) |

For example, use `DFA_CHALLENGE_MODE=yaw DFA_CROSS_FRAME_IDENTITY=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python app.py` in the prepared virtual environment. Setting only one research flag isolates its effect. The private trial station still requires explicit consent per login, a source unit and the actual presentation medium.

## Regression evidence

| Check | Measured result |
|---|---|
| Published functional records | Ten transactions per detector. All 20 verdicts, rejection reasons, display messages and frame dictionaries matched the release exactly on four-thread CPU. These include 22 detector scores and nine identity scores. Both historical screen misses and downstream identity rejections remain in the record. |
| Fresh paired roll controls | For each detector, ran the released source and the integration on the same two distinct control photographs with three controlled pose observations. Localization, screening and identity inference used the real models. Both revisions accepted both directed rolls and rejected stillness for motion. All six paired outcomes and frame measurements matched. The release and candidate each enrolled an ephemeral control template independently. |
| Optional research gates | Real MTCNN, FaceNet and Community Forensics scored three repeated still controls in yaw-plus-pair mode. All three reached both direct comparisons and the pair measurement. All three failed the yaw motion gate. Controlled landmark/vector tests separately exercised yaw in both directions, near-boundary motion, changed identity and pair-only rejection. |
| Preprocessing and fixed logits | On 48 locked comparisons the detector made zero decision changes. The largest absolute raw-logit difference versus archived research inference was 0.00011111 (rounded up). Across 52 processor cases the maximum normalized-pixel difference was 0.00000048 (rounded up). The archived route-score comparison above was exact. |
| Transaction and storage tests | 20 automated cases exercised early rejection, one template read on success, zero template reads on a first-frame screen rejection, malformed/missing data, per-session cancellation, frozen settings, temporary 0600 templates, concurrent enrollment, opt-in privacy and visible control labels. The station suite also verified repeat counts, operator corrections and preservation of original rows. |
| Camera controller | 12 Node tests checked both routes with and without station recording, native-size PNG, explicit consent fields, late-stream and late-encoder cleanup, cancel during countdown, failed start, retry, double-submit prevention, yaw prompt wording and page exit. These used simulated media APIs. |
| Evidence integrity | Reconstructed the historical metrics from 20,000 official, 1,974 external and 9,451 development rows, including the nested 1,000. Checked 115 archived files and 6,072 paired observations over 46 corruption conditions. These are integrity checks on existing evidence. |
| Offline setup | A fresh macOS ARM64 Python 3.11 environment installed all 46 pinned distributions from an isolated local wheel cache. Readiness checks loaded MTCNN, FaceNet and each selected detector with digest-verified local weights. |

The [paired decision record](../results/integration/decision-parity.json) and [processor record](../results/integration/processor-parity.json) are non-identifying summaries. Authorized historical fixtures were used only for local digital checks. No private participant template or trial ledger is required. Prior [robustness results](ROBUSTNESS.md), [matched detector comparison](IMPLEMENTATION_COMPARISON.md) and [demonstration](../demo/experimental-milestone.mp4) remain available.

### Repeat the checks

Run in the integration checkout with the offline environment active. The route and processor checks need the verified project dataset archive at `.runtime/development/official.zip` and the four authorized fixture PNGs under the ignored `samples/` directory. The archive-integrity check additionally uses the private preintegration source archive at `.runtime/milestone/preintegration.zip`. Keep trial station mode off and use default challenge settings for parity.

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DFA_DEVICE=cpu
export DFA_TRIAL_STATION=0 DFA_CHALLENGE_MODE=roll DFA_CROSS_FRAME_IDENTITY=0
mkdir -p .runtime/checks
python research/integration/test_transactions.py
node --test research/milestone/check_capture.js
python research/milestone/check_station.py
DFA_DETECTOR=community python research/milestone/functional.py --output .runtime/checks/functional-community.json
DFA_DETECTOR=incumbent python research/milestone/functional.py --output .runtime/checks/functional-incumbent.json
python research/integration/check_decisions.py
python research/milestone/check_integration.py --output results/integration/processor-parity.json
python research/milestone/verify_milestone.py
python research/comparison/check_results.py
```

## Remaining evidence

- **Physical comparison.** Preregister the acceptable genuine-rejection and latency trade-offs before comparing roll, yaw, roll-plus-pair and yaw-plus-pair. Alternate configuration order, retain first attempts and retries separately, and group observations by participant, source and device. Use fresh consented genuine attempts, phone stills and prerecorded media. Printed-photo trials require an available print. Previously discarded participant frames cannot establish paired yaw results.
- **Accessibility and camera devices.** Rendered-form checks cover label associations and viewport declarations. Controller tests cover state and transport. The optional real-browser check stopped before collecting viewport or keyboard results. A manual narrow-phone, keyboard-only, screen-reader and device-camera pass remains open. Browser permission prompts and negotiated resolution vary by device.
- **Security and generalization.** Neither gesture proves depth or continuous presence. The default roll gate also accepted two synthetic-motion controls in a separate local check. Its positive result alone cannot establish live presence. The model’s documented compression sensitivity, 2.63% real false-positive rate on the external all-image cohort and possible pretraining overlap still apply. Dedicated presentation-attack detection, robustness calibration, training-only augmentation and controlled adversarial evaluation remain research objectives. [Limitations](LIMITATIONS.md)

The local candidate is ready for review as a functional prototype. Promoting a new gesture or pair threshold requires comparative participant evidence. A release or change to either published branch is a separate owner decision.
