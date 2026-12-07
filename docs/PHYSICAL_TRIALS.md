# Participant trials and demo

Use the local prototype on the same Mac as the camera. A participant provides signed consent for the intended tests. Keep the consent form and participant media private. Choose an alphanumeric alias and use three distinct photographs for enrollment. A fresh fourth photograph is the positive photo-login trial. Keep the camera in its ordinary position and use the same claim and conditions across the presentation trials. Record the first completed attempt in every condition, including an unexpected acceptance. Keep subsequent attempts separately.

| Person or equipment needed | Action in the prototype | Evidence |
|---|---|---|
| Consenting participant and three photos | On the home page, check the consented enrollment trial box and enroll the alias. | Accepted count and a detector score for each localized image |
| Participant and a fresh fourth photo | Select **Genuine participant** in Photo login and submit the fourth image under the alias. | Fresh same-subject photo decision, detector score, cosine if reached |
| Participant in front of the camera | In Camera login choose **Genuine participant** and **Head-tilt challenge**. Capture the two frames using the on-screen prompts. | Genuine challenge decision, per-frame scores and measured angles |
| Printed photo of that participant | Choose **Printed photograph** and submit one **Single-frame photo login**, then one **Head-tilt challenge**, using the print as the camera subject. | Two witnessed physical print outcomes |
| Phone displaying a photo of that participant | Repeat the two camera checks, selecting **Phone-displayed photograph**. | Two witnessed screen-photo outcomes |
| Phone or display playing a prior video of that participant | Repeat the two camera checks, selecting **Prerecorded video** and using the prior clip as the camera subject. | Two witnessed moving-replay outcomes |

The physical media must reach the app through the camera. Record the trial ID from each result page. A trial label is the operator’s attestation to the source. A missing score means the transaction stopped at an earlier gate. A direct image upload, prerecorded digital control, or unit test has a different evidence category. An unavailable medium stays pending. Browser permission and positioning the subject or medium require a person at the Mac.

## Local trial station

From the project root, with verified models present, run:

```sh
DFA_TRIAL_STATION=1 DFA_DETECTOR=community DFA_ENROLL_DIR=.runtime/milestone/participant-enrollments \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 \
.venv/bin/python -m flask --app app run --host 127.0.0.1 --port 5054
```

Open the [private checklist](http://127.0.0.1:5054/trials). Use the previously enrolled alias if available. Each link selects the appropriate camera or upload route. Confirm the source number and tick **I consent to privately recording this attempt’s measurements on this Mac**. The checklist shows recorded transactions, regardless of acceptance. Capture errors before submission have no server decision. Close the camera tab when finished.

**Units of observation.** Use one number for each original photograph, clip, or live capture session. Reuse it across repeated attempts and routes. If the print and phone show the same photograph, they share a source. Two challenges in one live setup yield two transaction outcomes from one session. The two frames in a challenge produce only one authentication decision. The private report counts first observations and within-condition repeats and identifies shared source numbers across conditions. A new source from the same person still shares participant identity. The station cannot establish statistical independence.

A recorded row contains the operator’s label, source number, acquisition route, direction where applicable, outcome, reason, and exact scores, cosine similarities and roll angles for reached gates. Motion is recorded as passed, failed, not evaluated, or not applicable. Names, filenames, images and biometric templates do not enter the log. Participant results and aggregates stay outside the owner submission. An early stop can legitimately leave later scores absent.

If the operator selected the wrong medium, preserve the original transaction. In the ignored `results/private-trials/annotations.json`, key a note by the original trial ID and set `observed_kind` to `genuine`, `print`, `phone_photo`, `video_replay`, or `unknown`. Record the operator’s explanation in `note`. The checklist excludes mismatched media. The private ledger retains their scores as supplemental observations and preserves the entered label and source number. A confirmation can also document a correctly selected medium. Record unavailable materials by medium in the adjacent `availability.json`.

Run `.venv/bin/python research/milestone/physical_summary.py` to generate the private summary inside `results/private-trials/`. This entire directory is ignored. The owner packet includes the procedure only.

## Demonstration order

1. Show the experimental detector label, enroll the consented alias, and show the actual per-photo scores.
2. Submit the independent fourth photograph and show both the raw logit and cosine. Report whichever verdict the app returns.
3. Run the known synthetic control in `.runtime/milestone/demo/stylegan-1.jpg` against that alias. The reproducible functional check prepares the private fixture. The original demo portrait separately exercises an identity rejection.
4. Run the live challenge. Show its issued direction, result and stage measurements. Only use participant media in a recording with permission.
5. Summarize observed physical outcomes, the external false-positive rate and compression sensitivity. Identify any outstanding trial. The [42-second experimental demonstration](../demo/experimental-milestone.mp4) presents actual responses from an isolated Flask run with repository fixtures. The older 21-second video demonstrates the incumbent milestone.

## Comparing challenge configurations

The assignment checklist counts default roll with pair consistency off. Use separate, consented research runs for yaw or the additional pair check. The private ledger includes gesture, yaw where measured, optional pair cosine, source unit and gate outcome. Legacy rows retain their original meaning. Record the actual medium, distinguish repeated attempts from new sources, and keep participant identifiers, photos, templates, trial rows and signed forms outside Git. [Paired physical study still needed](INTEGRATION.md#remaining-evidence)
