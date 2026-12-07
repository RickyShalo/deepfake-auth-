# Security and privacy

The prototype studies a claimed identity presented through a photo or camera. Synthetic-image classification, face matching and a prompted gesture address different questions. The photo-only route remains available. The server receives client-supplied image bytes, and a successful two-frame check supplies no assurance of trusted camera hardware or continuous presence. A random direction, short expiry, starting-frame digest and one-use challenge constrain the camera transaction. [Authentication flow](ARCHITECTURE.md)

The prototype trusts its local process, model files, enrollment operator and filesystem. Enrollment requires three acceptable photos but has no independent identity proofing. Names and biometric templates reside on disk. Treat templates as sensitive, use trusted local template files, and obtain signed consent before recruiting participants. The team confirmed that no participants took part in the original milestone. These offline benchmarks recruited no new participants. The evaluation uses a temporary enrollment directory and removes the study template on completion.

External research runs in the project-owned Lima 2.0.3 Apple vz guest with a verified Ubuntu ARM64 base image, private disposable disk, SSH keys and LIMA_HOME. Host mounts, forwarding of SSH agents, proxy environment and user SSH keys are disabled. Public dataset requests run in the guest. Verified data returns by localhost SSH. Inference uses local cached weights with Hugging Face offline mode. No credentials are needed for the benchmark data.

The sanitized report replaces the terminal username and hostname within its embedded screenshot. The original report is kept in the ignored private cache. Older commits of the original checkout still contain the unredacted terminal screenshots. The local pre-push hook checks proposed histories for the two known screenshot blobs. GitHub publication is pending. A clone does not inherit a local Git hook. No history rewrite is part of this evaluation.

For detector development, the dedicated guest acquired public model data, the approved XGBoost wheel and the fixed external archive sample. Model revisions, weight digests, wheel verification and dataset transfer checks are recorded in the [study protocol](DETECTOR_DEVELOPMENT.md). The development VM, temporary disk and run-specific SSH keys were removed after verified transfer.

## Experimental milestone

The new screen is a research prototype. It uses verified local weights, accepts no remote model code, and keeps the prototype’s identity and motion checks. Native-resolution camera PNG uploads avoid another lossy encoding step. Opt-in trial logs store measurements and reasons in a private, ignored local directory. They contain no image bytes, names, embeddings or filenames. The operator-selected presentation category and claimed consent require human oversight. Keep physical input media, signed consent and the verified participant template private.

Adversarial robustness requires a separate, scoped and controlled security evaluation with representative threats, fixed decision rules, an independent evaluation set and explicit authorization. The corruption experiment measures predetermined ordinary image-quality changes. No adaptive attack success rate, spoof resistance or trusted camera provenance has been established. [Controls and caveats](ROBUSTNESS.md)

The app uses participant frames for the submitted request. Flask may spool large multipart uploads to temporary storage during processing. The application does not archive them. New templates from the trial station stay under the ignored `.runtime/milestone/participant-enrollments/` directory. The local owner overlay excludes all participant files, individual scores, trial IDs, aggregate summaries and consent records. The public checklist documents the protocol only.

The guided trial station binds the recording choice, source number and medium to each issued challenge. Form submissions require explicit opt-in for recorded station logins. Public demonstration footage uses repository fixtures in a separate temporary enrollment directory.
