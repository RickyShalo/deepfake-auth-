# Functional detector milestone

Community Forensics now screens the original RGB frame in enrollment, photo login and both camera frames. MTCNN still requires exactly one confident face, and FaceNet still extracts and matches the identity tensor. The cutoff is a raw fake-positive logit of 5.499437332153321. The interface displays the measured logit and cutoff. The incumbent remains selectable with `DFA_DETECTOR=incumbent` and keeps its tight crop and 0.50 softmax threshold. Model selection is explicit at process startup. Missing or mismatched weights stop scoring. [Model provenance](MODELS.md) · [Decision lock](../results/development/locked.json)

## Verified digital trials

The Flask test client submitted actual project files through enrollment and verification. The numerical strings in the rendered result pages were checked against the underlying measurements. Every run used a temporary enrollment and a private test log. The three generated benchmark inputs were fixed by ascending source hash in the synthetic comparison split before these trials. Their counts illustrate the route. They are too few to estimate a detection rate.

| Trial | Experimental result | Interpretation |
|---|---|---|
| Three enrollment photos | Accepted all three. Raw logits −2.265996, −6.545440 and −6.535784. | One template formed from three qualifying faces. |
| Reused first enrollment photo | Accepted, raw logit −2.265996, cosine 0.8874. | Positive control for template creation and lookup. |
| Separate repository probe | Accepted, raw logit −5.862835, cosine 0.8055. | Distinct file; the run supplies no independently witnessed identity or fresh capture. |
| Three fixed StyleGAN images | All three rejected by Community Forensics. Raw logits 13.156862, 14.085773 and 12.502579. | Each rejection occurred before FaceNet comparison. |
| Generated portrait in the historical demo | Detector passed it at −6.824918. Identity matching rejected the claim. | The generated input is a detector false negative even though login failed. |
| Identical digital camera frames | Motion gate rejected. | Complete server path through two successful image and identity screens. |
| Reused challenge, altered start, expired prompt | All rejected. | Verified server transaction behavior. Both signs of the motion rule passed isolated positive tests. |

Across 48 fixed comparison examples the CPU app reproduced every archived Metal decision. Maximum raw logit difference was 0.000112. Across 52 inputs, including non-square repository photographs, maximum normalized-pixel difference was below 0.000001. [Integration parity](../results/milestone/integration-parity.json)

The same digital trial suite also ran through the incumbent. Both modes retained their actual page messages and step-level records. [Community Forensics trials](../results/milestone/functional-community.json) · [Incumbent trials](../results/milestone/functional-incumbent.json)

## Camera quality audit

The previous client requested 640-pixel width and JPEG quality 0.90. The milestone requests 1920×1080 as an ideal and uses the actual negotiated video width and height for the canvas. Preview CSS changes display size only. Both captures use lossless PNG, one draw at native video resolution, and no extra client crop. The raw camera frame is RGB-decoded once at the application boundary; each model still performs its own required preprocessing. Browser and camera hardware can apply earlier compression, exposure changes or resampling. The screen reports negotiated dimensions, and submitted frame dimensions are included in opt-in trial measurements.

The client enforces a 24 MiB frame limit and the server allows 52 MiB per request. Oversized frames report an error. The mocked browser test checked both photo and challenge submission, PNG MIME type, full frame dimensions, binding of the original start file and release of the camera track. Submitted frame dimensions from physical trials are available to the participant in the private raw log. [Capture client](../statics/liveness.js) · [Capture test](../research/milestone/check_capture.js)

## Reproduce and review

```sh
.venv/bin/python research/milestone/functional.py
DFA_DETECTOR=incumbent .venv/bin/python research/milestone/functional.py
node research/milestone/check_capture.js
.venv/bin/python research/milestone/physical_summary.py
```

The local pre-integration snapshot at `.runtime/milestone/preintegration.zip` preserves the preceding source, documentation, validation and development evidence byte-for-byte. The earlier baseline snapshot also remains in `.runtime/development/baseline.zip`. Historical results describe their original revisions. [Preserved-file checksums](../results/milestone/preserved.json) · [Prior model comparison](DETECTOR_RESULTS.md)

The independently observed real false-positive rate was 2.63% and possible model pretraining overlap remains unresolved. Under JPEG quality 80 the locked threshold missed 209/500 synthetic comparison images. Live capture and physical media introduce further source shifts. No security assurance for face swaps or other generators follows from this integration. [External and compression results](DETECTOR_RESULTS.md) · [Physical workflow](PHYSICAL_TRIALS.md)

A portable [incumbent source archive](../research/milestone/incumbent-source.zip) contains the original application modules, templates, styles, camera client and requirements at their preserved hashes. It contains no biometric data. Extract it into a separate working directory and supply the original verified cached models to replay the historical app. When running the prior evaluation scripts against the current source tree, select `DFA_DETECTOR=incumbent` to reproduce the research configuration. Keep historical result directories read-only during comparisons.

## Assignment demonstration

The 42-second captioned demonstration uses response messages from a fresh, isolated Flask run with repository fixtures. It covers enrollment, separate-photo acceptance, a synthetic rejection, a synthetic false negative stopped at identity matching, and the identical-frame motion control. Its final scene reports the independent diffusion-face results and the preserved JPEG weakness. Participant footage and records remain private. [Experimental demonstration](../demo/experimental-milestone.mp4) · [Rebuild script](../research/milestone/make_demo.py) · [Verification of model citations](../results/milestone/model-citations.json)

The physical assignment uses a separate private report with source/session numbers, repeated measurements, stage-specific scores and actual verdicts. Operators can confirm or correct the medium after a transaction. The report preserves the original measurement and excludes mismatched presentations from the requested condition. The owner submission includes the procedure and the non-identifying research evidence. [Trial protocol](PHYSICAL_TRIALS.md) · [Submission checklist](SUBMISSION.md)
