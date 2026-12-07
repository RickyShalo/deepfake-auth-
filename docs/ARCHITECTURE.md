# Architecture

The local Flask prototype has three entry points. MTCNN localizes faces for all three. A qualifying detection supplies a standardized face tensor for identity matching. The experimental Community Forensics screen receives the original RGB frame and applies its configured resize and center crop. The historical fallback receives the MTCNN bounding-box crop.

| Entry point | Processing | State |
|---|---|---|
| Enrollment | Validate an alphanumeric name. For each photo, require exactly one qualifying face and a raw Community Forensics logit below 5.499437332153321 (fallback probability below 0.50). Average and normalize at least three accepted embeddings. Reject an existing name. | A normalized template in `enrollments/<name>.pt`. |
| Photo login | Look up the template, localize the face, apply the synthetic-image check, then compare the embedding to the template. Return scores and a decision. | Reads a template. |
| Camera login | Capture a starting frame, issue a random left/right prompt, then submit both frames. Apply the individual photo checks to each frame and measure the directed change in eye-line angle. | A session cookie identifies a one-use server challenge. |

The server stores the enrolled name, direction, selected gesture, optional pair-check flag, consented recording condition, SHA-256 digest of the starting frame and a monotonic expiry 45 seconds after issuance. The verification route consumes the challenge under a lock before checking the frames. The starting head roll must be within 10° of upright. The signed change must reach 12° in the requested direction. Uploaded frames are processed in memory. Restarting the single process clears challenges and regenerates the session key.

Photo login provides the comparison path used for the demo and still-image trials. The browser requests a camera only for the camera flow. The head-tilt experiment depends on two time-ordered observations. [Flask routes](../app.py) · [Camera client](../statics/liveness.js) · [Decision code](../verify.py)

The camera supports a single-frame photo submission and the original two-frame challenge. Opt-in operator labels and structured stage measurements support the physical trial workflow. [Camera and logging audit](MILESTONE.md) · [Physical protocol](PHYSICAL_TRIALS.md)

The opt-in assignment station at `/trials` routes uploads and camera submissions through the ordinary verification gates. It associates a challenge with the source unit and medium selected at issuance. A partial transaction leaves later measurements unavailable. First and repeated observations are summarized only inside the ignored trial directory.

## Combined local candidate

Both login routes call `authenticate`. Each reached frame has one landmark detection and one synthetic-image score. The first qualifying frame triggers a restricted, CPU-only read of the claimed template. After its shape, finiteness and nonzero norm pass validation, that tensor stays local to the transaction. Each frame that passes the detector gets a FaceNet embedding and its own direct template comparison. An early rejection returns immediately. One `Outcome` carries the decision reason, display messages, measured frame values and optional pair cosine. The result page and opt-in recorder consume this same object. [Verifier](../verify.py) · [Outcome](../outcome.py) · [Recorder](../trial_log.py)

Research yaw uses the same five MTCNN landmarks. Optional pair consistency reuses the two embeddings already compared with enrollment. If enabled, the pair is measured once both direct comparisons pass. A motion failure has precedence. A passed gesture followed by a failed pair check records a passed motion gate and a rejected login. The server binds both settings at issuance. Old records without setting fields are treated as default roll for the original assignment checklist. [Research settings](INTEGRATION.md#research-settings)

The browser requests a native-resolution video stream and encodes PNG only after the operator chooses capture. Cancel, error or leaving the page releases acquired tracks and clears files. Cancel invalidates an issued, known challenge using its ID and session. An interrupted start whose ID never reaches the browser expires after 45 seconds or is replaced by the next start in that session. The default capture is manual. A three-second pose timer is optional. Requests have a 52 MiB body limit, each decoded frame has a 24-megapixel limit, and enrollment accepts up to 32 submitted images per request.
