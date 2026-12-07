# Platform compatibility

[Install with Python 3.11 and pip](../README.md#install-and-run). All platforms use the same requirements and model checks. Community Forensics and FaceNet run on CPU by default. On Linux x86-64 or Windows, an optional step before the ordinary pip install selects CPU-only PyTorch wheels and avoids downloading CUDA libraries.

```sh
python -m pip install --no-deps --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu -c requirements.txt torch torchvision
```

The application reads Community Forensics from `.runtime/development/community/` and FaceNet from PyTorch’s checkpoint cache. Set `TORCH_HOME` before preparing weights and launching if a dedicated cache is needed. Keep private enrollments and opt-in trial records in user-only storage. Windows requires a local filesystem supporting hard links and private directory ACLs. [Model details and the project’s isolated download procedure](MODELS.md)

## Hosted checks

The [GitHub Actions matrix](../.github/workflows/compatibility.yml) runs three independent standard runners with Python 3.11. Each installs the same requirements, verifies and loads the model files, performs actual detector and identity inference on constructed inputs, starts `app.py` and requests the homepage over loopback, then runs the existing 20 transaction regressions. Only read access to repository contents is granted. These checks need no dataset, participant files, persisted cache or artifact uploads.

On the local Apple Silicon Mac, Python 3.11.17 loaded the verified models. The gray control produced logit −5.734866, the embedding norm was 1.000000, the application returned HTTP 200 and all 20 transaction tests passed. This run reused the verified model cache. Hosted results are pending the first approved review-branch run. The CPU smoke test uses a gray image and a zero tensor. It checks inference and output validity. The transaction regressions use controlled model responses to check the authentication gates. Neither exercise is a human login, a browser camera session or a physical attack trial.

## Earlier measured results

| Environment | Evidence from the public image controls |
| --- | --- |
| Apple Silicon, macOS 26.4 | Native CPU and Metal passed enrollment, photo verification, synthetic rejection and digital challenge checks. |
| Intel macOS build | CPU controls passed under Rosetta. Native Intel hardware remains untested. |
| Ubuntu 24.04 ARM64 | Offline pip installation and CPU authentication controls passed inside Lima. |
| Ubuntu 24.04 x86-64 build | CPU controls passed under QEMU inside Lima. Emulation required omitting procfs and emitted CPU-library warnings. Native hardware was untested in that study. |
| Windows x86-64 | The previous study verified 50 CPU wheel digests and the x64 extension headers. It did not execute Windows. |

All five earlier execution configurations displayed cosine 0.9924 for the same-source control. Each of the four OS/architecture environments passed the 20 transaction tests. Those results belong to the earlier study, independently of the hosted matrix. All full-precision scores and kit manifest digests are preserved. CUDA inference, Windows desktop editions and physical-device behavior need independent evidence. [Full earlier results](../results/platforms/verification.json) · [Physical trial scope](PHYSICAL_TRIALS.md)
