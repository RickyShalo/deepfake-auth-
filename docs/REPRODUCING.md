# Reproducing software checks

## Public release

Follow the [installation and verification steps](../README.md#install-and-run) on a fresh checkout. Use the [CPU and Python controls](../README.md#verify-the-release) and [Node and Firefox checks](PLATFORMS.md). The CPU check uses a gray image and a zero tensor. The regression suite uses invented transaction inputs, including exact boundary cases and error paths. The browser test uses a synthetic camera in a disposable profile. It requires Node 22+ and Firefox. Set the environment variable `PYTHON` to your environment's interpreter if it is outside the default project virtual environment.

The [standalone arithmetic audit](../research/reassessment/overlap_check.py) generates its own vectors. The following checks require no biometric reference data or research heads.

```sh
python -B -m unittest research.phase8.test_quantum research.phase8.test_web research.phase8.test_worker.Protocol
```

## Separately authorized preview

Use the [preview asset checklist](PHASE8.md#optional-research-setup). With the station running, a second terminal can run `node research/phase8/browser.mjs 5088`. It tests permission denial, retries, gaps, cancellation, no-face handling and the replay controls. The successful display fixture in that browser check is explicitly simulated. It cannot validate recognition. Browser check screenshots remain under ignored local storage.

The [worker controls](../research/phase8/test_worker.py), [route parity](../research/phase8/test_route.py) and [login comparison](../research/phase8/test_parity.py) have additional opt-in cases. They require the original authorized milestone controls in ignored local storage. Missing controls skip those cases. The research interpreter also needs access to the isolated native OpenCV library. Do not replace the controls with participant records. The [invented sequence demo](../research/phase7_time/demo.py) uses the trained heads with fabricated measurements.

## Historical studies

| Source under `research/` | Scope |
| --- | --- |
| `development`, `comparison`, `milestone`, `attacks` | Image benchmarks, detector selection, digital stress and camera controls |
| `sensory`, `perceptual`, `view_memory`, `predictive_memory` | Adaptation, frozen identity encoders and memory comparisons |
| `temporal`, `reasoning` | Geometric predictions, uncertainty and evidence rules |
| `perception`, `readout`, `reassessment` | Frozen spatial and class features, pooling and arithmetic controls |
| `phase6` and related folders | Independent measurement, training, active selection and controls |
| `phase7` and related folders | Detail, forecasting, retention, timing, origin and roster controls |
| `engineering`, `integration`, `platforms`, `phase8` | App tests, temporary station, observer and simulation |

These are selected study implementations. Datasets remain with their providers. The release omits participant-level inputs and outputs, media, training caches, sealed rosters, private protocols and original fitted heads. Some historical scripts depend on those exact files, earlier checkouts, additional libraries such as XGBoost or study-specific environments. Some source utilities can fetch data when invoked. Do not run them as setup or use them without authorization. The study checks on fabricated inputs do not reopen sealed populations. The public app and classroom login depend on none of these historical study runs.

Keep raw inputs, outputs and checkpoints outside source control. [Provider rights](ASSETS.md) and [aggregate findings](RESEARCH.md) apply to distinct tasks. Numerical agreement with an offline observer establishes implementation parity. It gives no estimate of physical performance.
