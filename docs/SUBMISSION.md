# Assignment submission materials

| Deliverable | Evidence ready for review |
|---|---|
| Functional prototype | [Architecture](ARCHITECTURE.md), [installation and usage](../README.md), [recorded route checks](MILESTONE.md) |
| Final demonstration | [42-second captioned MP4](../demo/experimental-milestone.mp4). The six scenes present actual results from isolated Flask fixture submissions and the verified external benchmark. |
| Detection and robustness | [Development and external results](DETECTOR_RESULTS.md), [corruption curves and gate outcomes](ROBUSTNESS.md), [limitations and future studies](LIMITATIONS.md) |
| Model attribution | [Citations](references.md), [verified primary metadata and revision hashes](../results/milestone/model-citations.json), [model configurations](MODELS.md) |
| Historical report | [Sanitized Project 3 PDF](reports/Project3.pdf) |
| Participant-only assignment evidence | Use the [private trial workflow](PHYSICAL_TRIALS.md). The testing Mac holds the actual scores, verdicts, reasons, source groups, first observations and repeats. Keep this evidence and all participant media outside the owner packet. |

## Presenter sequence

1. Introduce the experimental whole-image detector and its locked decision threshold. Show the first three demo scenes for enrollment, a separate-photo login and a labeled synthetic rejection.
2. Show the historical generated portrait that the detector missed. Read the identity-stage reason for its final rejection.
3. Show the identical-frame challenge control. If presenting authorized physical evidence privately, distinguish an early gate rejection from a failed motion check, and report incomplete or unavailable conditions.
4. End on the independent real-image false-positive rate (26/989, 2.63%) and the JPEG quality-80 result (209/500 synthetic images missed). Explain the limits of a single participant and reused media.

For the December 6 assignment, check signed consent forms for every participant and confirm a private delivery method with the instructor. The in-app recording checkbox documents opt-in for an attempt. A signed form requires separate verification. See the [criterion-by-criterion comparison](IMPLEMENTATION_COMPARISON.md).

## Owner review and publication

- [x] Build the local final demonstration with `.venv/bin/python research/milestone/make_demo.py`. It uses only the project’s approved digital fixtures and temporary demo enrollment.
- [x] Check the sources, detector hashes and the recorded functional and robustness evidence. Preserve all unfavorable findings.
- [ ] Review the local private ledger with the participant if required. Check the actual medium and retain any operator corrections alongside the raw measurements. A transaction with two measured frames yields one authentication outcome. Direct image uploads have a separate evidence category. Keep participant results, including aggregates, private.
- [x] Verified the initial 202-file release overlay and every reachable commit and blob. The earlier screenshot-redacted milestone still contained an enrollment template and fixture photographs, so the release uses the shared early benchmark ancestry and a separately reviewed snapshot. Previous identifiable media, templates and the obsolete root report are excluded. The complete private snapshot remains local.
- [x] Published the owner-approved branch separately and verified its contents from the project’s disposable Lima guest. The team’s main was preserved. New commits require a separate review and authorization.
- [ ] Submit the [published functional prototype branch](https://github.com/RickyShalo/deepfake-auth-/tree/jaedon/functional-prototype) and [demonstration](https://github.com/RickyShalo/deepfake-auth-/blob/jaedon/functional-prototype/demo/experimental-milestone.mp4) through the course submission channel. The instructor submission itself remains separate.

The research backlog covers robustness-oriented calibration, training-only augmentation, dedicated presentation-attack detection and a separately controlled adversarial robustness evaluation. [Research objectives](LIMITATIONS.md)
