# Functional Prototype submission

**November 30–December 6, 2026 · 15 points**

Deepfake Auth combines face verification, whole-image synthetic-image detection and a randomized camera challenge. The team is Jaedon, Raphael and Michael. The final application is the combined implementation from `7b220c2`. The verification below ran on that implementation with the default roll challenge and original thresholds.

[GitHub repository](https://github.com/RickyShalo/deepfake-auth-) · [42-second demonstration](../demo/experimental-milestone.mp4) · [Previously published submission branch](https://github.com/RickyShalo/deepfake-auth-/tree/jaedon/functional-prototype)

## Assignment audit

| Requirement | Evidence |
|---|---|
| Working login displaying real scores | Three qualifying enrollment photos produced a temporary template. A separate repository probe was accepted with raw logit −5.862835 and FaceNet cosine 0.8055. Both appeared on the result page. This is a digital control. The photographed person’s identity is not independently established by the fixture. A fresh same-participant login was evaluated separately in the private station. |
| Integrated detector producing real predictions | Community Forensics rejected three fixed StyleGAN probes before identity matching. The demonstrated rejection scored 13.156862. A different generated portrait scored −6.824918, passed the synthetic-image check and was rejected at identity. |
| Progress on liveness | Live login binds the starting capture to a one-use, 45-second prompt. Both frames are screened and checked against enrollment. Controlled left and right rolls passed. Identical frames failed motion. Expired, reused and altered-start challenges were rejected. Camera cancellation and retry passed automated tests. |
| Level 1 photo and Level 2 replay tests with primary results | The physical station tested a phone-displayed still and a prerecorded clip through both single-frame and prompted camera routes. The private instructor brief gives the observed verdicts by medium and route, rejection reasons, repeat sources and untested conditions. Physical observations come from the pre-integration station using the preserved default configuration. Fresh final regressions used digital inputs. Participant measurements and counts are restricted to private delivery. |

[Functional gate evidence](MILESTONE.md) · [Score parity and test commands](INTEGRATION.md) · [Physical protocol](PHYSICAL_TRIALS.md) · [Final verification record](../results/milestone/final-verification.json)

## Demonstration

| Time | What the viewer sees |
|---|---|
| 0–7 s | Enrollment scores and template creation |
| 7–14 s | Successful photo login with detector logit and identity cosine |
| 14–21 s | Rejected synthetic probe and detector score |
| 21–28 s | A detector miss, followed by an identity rejection |
| 28–35 s | An identical-frame challenge rejected for insufficient motion |
| 35–42 s | External benchmark and JPEG recompression weakness |

The captions reproduce actual Flask responses from authorized digital controls. The video contains no participant footage. Rebuilding it with the final application reproduced the existing GitHub video byte for byte. [Published demonstration at the verified revision](https://github.com/RickyShalo/deepfake-auth-/blob/4c5131c46617d809ab66fe245da5a3d43afb4bb7/demo/experimental-milestone.mp4)

## Models, fixed decisions and limits

| Stage | Implementation |
|---|---|
| Face localization | Zhang et al. (2016), MTCNN. Require exactly one detection at confidence ≥0.95. The standardized 160×160 face with margin 12 is used for identity. [Paper](https://arxiv.org/abs/1604.02878) |
| Claimed identity | FaceNet-style InceptionResnetV1 from facenet-pytorch with VGGFace2 weights. Compare to the normalized mean enrollment embedding. Cosine ≥0.60 passes. [Schroff et al. (2015)](https://arxiv.org/abs/1503.03832) · [Cao et al. (2018)](https://arxiv.org/abs/1710.08092) |
| Synthetic-image detection | Park and Owens (CVPR 2025), Community Forensics ViT-S. Whole RGB image, bicubic shortest edge 440, centered 384×384 crop and CLIP normalization. Reject at raw logit ≥5.499437332153321. [Paper](https://openaccess.thecvf.com/content/CVPR2025/html/Park_Community_Forensics_Using_Thousands_of_Generators_to_Train_Fake_Image_CVPR_2025_paper.html) |
| Liveness | Roll starts within ±10° and must change ≥12° in the prompted direction. Optional yaw and frame-pair cosine use existing landmarks and embeddings. Both are off by default. |

On the full official test split the detector found 9,964/10,000 synthetic images and flagged 127/10,000 real images. On the external set, 26/989 real images were flagged. At JPEG quality 80 it missed 209/500 synthetic diagnostic inputs. These are image-classifier measurements. They do not estimate physical spoof resistance. Pretraining overlap remains possible. [Benchmark comparisons](IMPLEMENTATION_COMPARISON.md) · [Corruption study](ROBUSTNESS.md) · [Versions, fallback and thresholds](MODELS.md) · [Model citations](references.md)

## Handoff and remaining tasks

- Publish the reviewed combined revision after owner approval. Supply an immutable GitHub commit link with the demo in the course submission. Until publication, the existing submission branch points to the preceding milestone.
- Complete and verify the applicable signed consent documentation, confirm the instructor accepts the timing and form, and deliver signed forms and the private primary-results brief only through the approved course channel. A recording checkbox records an operator choice, not a signature.
- Confirm the scope of any earlier teammate webcam testing. The original benchmark and later dataset analyses recruited no new participants. Verify the source and permissions for existing photographs before any wider use.
- Comparative physical yaw and pair-check trials, dedicated spoof detection, compression robustness, calibration on separate development data and independent adversarial evaluation remain open. A real-browser mobile, keyboard and screen-reader pass is also pending. [Remaining research](LIMITATIONS.md)
