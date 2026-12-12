# Part 3 attack evaluation

These are historical measurements. A detector benchmark scores images, while live login requires both frames to clear every reached gate. A wrong-person rejection gives no credit to the synthetic screen or motion test.

| Observation | Measured outcome | What it establishes |
| --- | --- | --- |
| Whole-frame official test set | 9,964/10,000 StyleGAN images detected, 127/10,000 authentic images flagged | Strong discrimination on that image source |
| External DiffusionFace subset | 877/985 detected, 26/989 real images flagged | Transfer errors include 108 synthetic misses. Generator and processing history both changed. |
| Fixed in-app StyleGAN controls | 3/3 stopped by the synthetic screen | Detection preceded identity on those examples |
| Historical generated portrait | Passed screening and failed identity | A detector miss despite transaction rejection |
| Clean corruption panel | 64/64 detected, 1/64 authentic images flagged | Matched digital baseline |
| JPEG quality 85 and 60 | 7/64 and 62/64 synthetic misses | Large score shift after re-encoding |
| Medium and strong simulated dim capture | 52/64 and 64/64 synthetic misses | A digital stress test with combined changes |
| Strong simulated messaging copy | 57/64 synthetic misses | Resampling and compression combined |
| Still and slideshow controls | Motion failed on 6/6 still and 2/2 slideshow pairs | Limited two-frame controls |
| Flat-image rotation | Roll passed 5/8. Yaw passed 1/8 before the eye-line correction and 0/8 after. | Two-dimensional movement can resemble the prompt. The correction removed a specific geometric confound. |
| Flat-image perspective changes | 0/4 passed either geometric check | Four simulations give little evidence about physical attacks. |

The corruption conditions reuse sources. These counts cannot be pooled into independent attempts. Digital changes can remove image details or introduce new artifacts. The study did not identify the exact features responsible for the errors. Likewise, a video can depict the requested movement without establishing current presence.

The team kept the [original movement evaluation code](research/attacks/geometry_attacks.py) and [digital study runner](research/attacks/run_attacks.py). Any additional trials require authorization, local-only storage and clear labels for physical versus simulated evidence. The [presenter guide](docs/PHASE8.md) specifies how to report a live demonstration. No individual trial outcomes or media are included.
