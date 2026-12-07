# Platform compatibility

[Install with Python 3.11 and pip](../README.md#install-and-run). All platforms use the same requirements and model checks. Community Forensics and FaceNet run on CPU by default. On Linux x86-64 or Windows, an optional step before the ordinary pip install selects CPU-only PyTorch wheels and avoids downloading CUDA libraries.

```sh
python -m pip install --no-deps --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu -c requirements.txt torch torchvision
```

The application reads Community Forensics from `.runtime/development/community/` and FaceNet from PyTorch’s checkpoint cache. Set `TORCH_HOME` before preparing weights and launching if a dedicated cache is needed. Keep private enrollments and opt-in trial records in user-only storage. Windows requires a local filesystem supporting hard links and private directory ACLs. [Model details and the project’s isolated download procedure](MODELS.md)

## Hosted checks

The [GitHub Actions matrix](../.github/workflows/compatibility.yml) runs three independent standard runners with Python 3.11. It runs on pushes to `main` or the compatibility review branch and can also be started from the Actions tab. Each runner installs the same requirements, verifies and loads the model files, performs actual detector and identity inference on constructed inputs, starts `app.py` and requests the homepage over loopback, then runs the existing 20 transaction regressions. Only read access to repository contents is granted. These checks need no dataset, participant files, persisted cache or artifact uploads.

On December 7, 2026, all three hosted jobs passed for commit `cd94af8`. Each verified the model hashes, loaded MTCNN, FaceNet and Community Forensics, and returned HTTP 200 from the application on localhost. The FaceNet embedding norm was 1.000000 on each runner. The logit below is the raw Community Forensics score for the same gray image. [Full Actions run](https://github.com/RickyShalo/deepfake-auth-/actions/runs/47774482774)

| Hosted system | Python | PyTorch | CPU logit | Transaction tests |
| --- | --- | --- | ---: | ---: |
| [Windows Server 2025 x64](https://github.com/RickyShalo/deepfake-auth-/actions/runs/47774482774/job/146478372675) | 3.11.9 | 2.2.2+cpu | -5.734864 | 20/20 |
| [Ubuntu 26.04 x86-64](https://github.com/RickyShalo/deepfake-auth-/actions/runs/47774482774/job/146478372668) | 3.11.18 | 2.2.2+cpu | -5.734864 | 20/20 |
| [macOS 26 ARM64](https://github.com/RickyShalo/deepfake-auth-/actions/runs/47774482774/job/146478372267) | 3.11.9 | 2.2.2 | -5.734864 | 20/20 |

The Windows and Ubuntu jobs used the CPU-only PyTorch install above. The macOS job used the shared requirements directly. The local Apple Silicon check on Python 3.11.17 also passed with an existing verified model cache (logit −5.734866). GitHub-hosted Python was selected with `actions/setup-python`, so these runs cover application installation into a provisioned Python environment.

The smoke test uses a gray image and a zero tensor. It establishes CPU model execution and output validity. The 20 transaction regressions use controlled model responses to exercise authentication logic and enrollment storage. The hosted matrix did not test a genuine human login, camera access, browser interaction, physical replay attacks or CUDA. Windows desktop editions and native Intel Macs were not exercised.

## Earlier measured results

| Environment | Evidence from the public image controls |
| --- | --- |
| Apple Silicon, macOS 26.4 | Native CPU and Metal passed enrollment, photo verification, synthetic rejection and digital challenge checks. |
| Intel macOS build | CPU controls passed under Rosetta. Native Intel hardware remains untested. |
| Ubuntu 24.04 ARM64 | Offline pip installation and CPU authentication controls passed inside Lima. |
| Ubuntu 24.04 x86-64 build | CPU controls passed under QEMU inside Lima. Emulation required omitting procfs and emitted CPU-library warnings. Native hardware was untested in that study. |
| Windows x86-64 | The previous study verified 50 CPU wheel digests and the x64 extension headers. It did not execute Windows. |

All five earlier execution configurations displayed cosine 0.9924 for the same-source control. Each of the four OS/architecture environments passed the 20 transaction tests. Those results belong to the earlier study, independently of the hosted matrix. All full-precision scores and kit manifest digests are preserved. CUDA inference, Windows desktop editions and physical-device behavior need independent evidence. [Full earlier results](../results/platforms/verification.json) · [Physical trial scope](PHYSICAL_TRIALS.md)
