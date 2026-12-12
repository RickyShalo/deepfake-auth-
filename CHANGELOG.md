# Release history

## Phase 8 · Supervised classroom release

- Integrated camera enrollment, editable photo selection, interactive head-position guidance and a readable first-failure explanation. Preserved the team’s eye-line correction for yaw and added a rotated-landmark regression test.
- Added an opt-in temporary station with an independent research replay and an ideal simulated Hadamard test. The default login does not require the research bundle.
- Expanded the Python 3.11 compatibility workflow, simulated-browser controls and [setup instructions](docs/PLATFORMS.md).
- Retained the earlier enrollment prototype under `research/enrollment_prototype/` for comparison. Only `templates/` and `statics/` serve the app. The two Part 3 evaluation scripts now reside in `research/attacks/` as their project-root assumptions require.
- Consolidated prior reports into [aggregate results](docs/RESEARCH.md) and [attack findings](ATTACKS.md). The public source snapshot excludes historical media, binary reports, archives, individual measurements and local bundles. Source history preceding this release remains unchanged.

## Earlier work

The original functional prototype combined face detection, the whole-image synthetic screen, embedding comparison and a prompted camera check. Subsequent work added CPU compatibility checks, a live enrollment prototype and the Part 3 evaluation. The team corrected the optional turn calculation to measure along the eye line. Moving a flat image still exposed a weakness in the default tilt prompt.
