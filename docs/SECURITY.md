# Safe classroom use

This project is for local, supervised research. It has no production account lifecycle, independent identity proofing, robust presentation-attack defense or secure camera attestation. A two-frame measurement cannot establish continuous presence. Do not expose the Flask server to a network or use it to protect real accounts.

- Work in a dedicated, private OS account on a trusted computer. Restrict repository, model caches, temporary storage, enrollment and log directories to that operator. Close unrelated websites. Use a fresh browser profile and loopback. Do not enable debugging, tunneling, recording extensions or request-body logs.
- Obtain consent for each capture, use and display. Supervise enrollment to ensure all accepted photos belong to one intended person. Never include names in aliases or attach examples to public issues. Do not import templates, serialized Python objects or weights from other people.
- Use the [temporary station](PHASE8.md) for presentations. It creates separate enrollment storage on each launch. Stop it normally and verify cleanup. A crash, operating system swap or multipart upload spooling can leave local traces. Clearing the screen does not guarantee secure erasure.
- The ordinary app stores reusable biometric templates under `enrollments/` or `DFA_ENROLL_DIR`. Optional consented trial saving writes sensitive measurements under `results/private-trials/` or `DFA_TRIAL_LOG`. Leave recording unchecked and trial mode off. Protect any authorized files under a documented retention policy. Never share them through Git, logs, cloud sync or screenshots.
- The guide processes reduced camera images locally. The preview uses fresh references and a bounded sequence. It does not enroll an account or return feature vectors. Its scalars and traces are still sensitive. Clear the preview and close the camera after use.

## Software trust

The historical Python 3.11 stack is pinned for reproducibility. Use trusted software sources and check model digests before loading. The pinned PyTorch version is affected by [CVE-2025-32434](https://github.com/advisories/GHSA-53q9-r3pm-6pq6). Even restricted loading is unsafe on untrusted checkpoints. The login uses verified model files and creates its own templates locally. Never use a shared or externally writable template store. Do not use untrusted uploads. A production system would require a supported dependency stack, a safe storage format and fresh validation.

The repository excludes media, research weights, data archives, per-observation results, private ledgers, credentials and runtime caches. The two JSON locks contain public configuration, aggregate statistics and file checksums. Ignore rules are a backstop. Review every proposed file and commit for sensitive content and permissions. Deleting a file from a new revision cannot erase earlier history.
