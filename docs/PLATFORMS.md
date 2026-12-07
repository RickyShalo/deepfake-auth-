# Platform installation and verification

This local development candidate is based on published `main` at `f70f98d`, which includes the post-submission documentation corrections. CPU remains the default. A kit belongs to one operating system, processor architecture and PyTorch build. The manifests pin CPython 3.11 wheels by SHA-256 and include the same four model artifacts as the Apple Silicon release. Some packages provide several compatible wheels. Keep every file in the selected manifest together.

| Target | Offline kit | Runtime evidence |
| --- | --- | --- |
| Apple Silicon, macOS 14+ wheel set | [Apple Silicon](install-macos-arm64-cp311.txt) | Native CPU and Metal tested on macOS 26.4. Earlier empty-cache installation audited on this Mac. |
| Intel Mac, macOS 14+ wheel set | [Intel Mac](platforms/intel-mac.txt) | Intel Python, offline pip install and CPU inference tested under Rosetta on Apple Silicon. Native Intel hardware and Intel-Mac Metal remain untested. |
| Ubuntu 24.04 ARM64 | [Linux ARM64 CPU](platforms/linux-arm64.txt) | Native ARM64 guest in Lima. Fresh venv, offline pip and actual CPU authentication tested. |
| Ubuntu 24.04 x86-64 | [CPU](platforms/linux-x64-cpu.txt) · [CUDA 12.1](platforms/linux-x64-cu121.txt) | CPU login and all 20 regression controls passed under QEMU in Lima. Native hardware and CUDA remain untested. |
| Windows x86-64 | [CPU](platforms/windows-cpu.txt) · [CUDA 12.1](platforms/windows-cu121.txt) | All 50 CPU wheels checksum-verified in Lima. The torch and torchvision extension headers identify x86-64. Installation, NTFS behavior and application execution await a Windows runner. CUDA resolution only. |

The Linux wheel selections target glibc 2.39. The Intel Mac kit targets macOS 14 or newer. These tests do not cover Alpine/musl, 32-bit processes, Windows ARM, older macOS releases, browser camera hardware or physical attacks. [Measured public controls](../results/platforms/verification.json)

## Proposed changes for review

- Express model-lock keys with forward slashes and read model metadata as UTF-8. Windows-native path separators previously caused a lookup failure before model loading.
- Accept matching PyTorch and torchvision CPU or cu121 build suffixes while checking the original package version pins. A mismatched pair fails setup.
- Close the temporary template before creating its final hard link. The transaction still publishes a complete template exactly once. On Windows, reject reserved device filenames before opening a template. Retain the POSIX file-mode assertion on POSIX and verify NTFS access separately on Windows.
- Add platform-specific offline manifests, a standard-library checksum verifier and public application controls. CPU remains the default. MPS and CUDA remain explicit opt-ins unless the operator requests automatic selection.

The native Mac CPU run reproduced the published code’s two raw detector scores and displayed cosine exactly. Small floating-point differences occur across backend builds. The same fixed thresholds apply to all tests. Existing benchmark and participant results belong to their original experimental conditions.

## Assemble the kit in Lima

Use the project-only Lima runtime, verified base image and dedicated guest SSH configuration. Keep host mounts empty and agent, public-key import, X11, proxy propagation and port forwarding disabled as described in the [guest setup](MODELS.md#isolated-download-guest). The acquisition guest can be ARM64 even for a Windows or x86-64 target. Its standard Python must be 3.11 or newer. A full CUDA kit needs extra disk space for multiple large runtime libraries. Increase the disposable guest disk before creation if needed.

From the acquisition Mac in this candidate checkout, set `manifest` to **one** table entry. Use a new guest and a new destination for each kit. A nonzero exit from any step means stop. The following example uses the guest named `kit` from the linked setup.

```sh
(
  set -eu
  manifest=docs/platforms/linux-arm64.txt
  kit="$PWD/.runtime/offline-kit-linux-arm64"
  cfg="${LIMA_HOME:?}/kit/ssh.config"
  guest() { ssh -F "$cfg" -o ForwardAgent=no -o ClearAllForwardings=yes lima-kit "$@"; }
  guest 'umask 077; mkdir /tmp/dfa-platform-kit'
  guest 'cat > /tmp/dfa-platform-kit/manifest' < "$manifest"
  guest 'cat > /tmp/dfa-platform-kit/offline_kit.py' < research/platforms/offline_kit.py
  guest 'cd /tmp/dfa-platform-kit && python3 offline_kit.py manifest files --fetch'
  mkdir -p "$kit"
  scp -q -r -F "$cfg" -o ForwardAgent=no -o ClearAllForwardings=yes \
    lima-kit:/tmp/dfa-platform-kit/files/wheels lima-kit:/tmp/dfa-platform-kit/files/community \
    lima-kit:/tmp/dfa-platform-kit/files/torch "$kit/"
  python3.11 research/platforms/offline_kit.py "$manifest" "$kit"
)
```

On a different target, carry only the reviewed candidate source and that verified kit using read-only media or an equivalent project-only transfer. Reverify at the destination against the manifest in the reviewed checkout. The signed forms, trial station, personal photos, source enrollment directory and host credential stores have no role in setup. Model sources and expected digests are documented separately. [Model provenance](MODELS.md)

### How the manifests were produced

The new manifests were resolved inside Lima using uv 0.13.1, CPython 3.11.17, binary distributions only and the published `requirements.txt`. The original Apple Silicon manifest is retained. To inspect the Linux ARM64 resolution again inside a disposable guest with that toolchain, use the following command.

```sh
uv pip compile --no-config --only-binary :all: --python-version 3.11.17 \
  --python-platform aarch64-manylinux_2_39 --format pylock.toml \
  -o pylock.linux-arm64.toml requirements.txt
```

For Intel macOS, use `x86_64-apple-darwin` with `MACOSX_DEPLOYMENT_TARGET=14.0`. For Windows use `x86_64-pc-windows-msvc`, and for Linux x86-64 use `x86_64-manylinux_2_39`. On these last two targets add either `--torch-backend cpu` or `--torch-backend cu121`. Each manifest retains each selected wheel URL, its decoded filename and its SHA-256 from the resolver output, followed by the four published model records. Resolving again is an upstream metadata comparison. The retained manifests are the inputs for reproducing these kits.

## Install offline on macOS or Linux

Use a private local filesystem with working hard links. Start in the repository root using a **native CPython 3.11** installation with venv and ensurepip. A distribution may package venv separately. The tests used 3.11.17. The target needs no package-index access or new installer helper. Choose the matching manifest and absolute kit path below. Keep the environment variables in the shell that launches the application.

```sh
set -eu
manifest=docs/platforms/linux-arm64.txt
kit="$PWD/.runtime/offline-kit-linux-arm64"
python3.11 -c 'import platform, sys; print(platform.system(), platform.machine(), sys.version); assert sys.version_info[:2] == (3,11)'
python3.11 research/platforms/offline_kit.py "$manifest" "$kit"
mkdir -p .runtime/development/community
cp "$kit/community/"* .runtime/development/community/
export TORCH_HOME="$kit/torch" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export DFA_DEVICE=cpu DFA_ENROLL_DIR="$PWD/enrollments"
python3.11 -m venv .venv
.venv/bin/python -m pip --isolated install --no-index --no-cache-dir --only-binary=:all: --find-links "$kit/wheels" -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python setup.py --check
.venv/bin/python app.py
```

For the existing Apple Silicon uv installation procedure, use the [README](../README.md#first-time-setup-on-apple-silicon). Launch from the same private checkout each time. If using an existing enrollment directory, explicitly select it with `DFA_ENROLL_DIR`. No migration is required.

## Windows x86-64 trial procedure

Use a **fresh Windows x86-64 VM on a separate machine with Hyper-V already enabled**. Use a checkpoint, a standard local account, basic console session, a disconnected virtual NIC and a local NTFS workspace under the test user's profile, outside cloud-synchronized folders. Deliver the candidate, the kit and an approved x64 CPython 3.11 installer on a read-only virtual ISO. Set up Python for the test account inside the guest. Leave enhanced-session drive/clipboard redirection, shared folders, webcam redirection and credential sharing off. Restore the checkpoint after testing. This procedure requires no security changes on the development Mac. [Hyper-V checkpoints](https://learn.microsoft.com/en-us/windows-server/virtualization/hyper-v/checkpoints) · [Enhanced session and device sharing](https://learn.microsoft.com/en-us/windows-server/virtualization/hyper-v/enhanced-session-mode)

From PowerShell at the private checkout, run each line only after the previous command succeeds. Set the kit location to the actual absolute destination. Prefer the CPU kit for this first trial.

```powershell
$kit = (Resolve-Path .\.runtime\offline-kit-windows-cpu).Path
py -3.11 -c "import platform,sys; print(platform.machine(),sys.version); assert platform.machine().upper()=='AMD64' and sys.version_info[:2]==(3,11)"
py -3.11 research/platforms/offline_kit.py docs/platforms/windows-cpu.txt "$kit"
New-Item -ItemType Directory -Force .\.runtime\development\community | Out-Null
Copy-Item "$kit\community\*" .\.runtime\development\community\
$env:TORCH_HOME = Join-Path $kit 'torch'
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:DFA_DEVICE = 'cpu'
$env:DFA_ENROLL_DIR = Join-Path (Get-Location).Path 'enrollments'
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip --isolated install --no-index --no-cache-dir --only-binary=:all: --find-links "$kit\wheels" -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe setup.py --check
.\.venv\Scripts\python.exe app.py
```

Open `http://127.0.0.1:5000/` inside the guest. Verify the ACL of the enrollment and opt-in trial directories with `icacls`. Windows inherits ACLs from the parent directory. POSIX mode 0600 does not establish Windows access control. Use public controls for enrollment, duplicate aliases, synthetic rejection, stationary and directed challenges. Verify the completed template can be reopened and that usernames such as `CON` are rejected before storage. A missing runtime DLL is a failed installation to record with its filename, Python architecture and PyTorch build. Browser camera and physical trials require an independently authorized session.

## Measured controls

| Environment | Real control logit | Synthetic control logit | Displayed same-source cosine |
| --- | ---: | ---: | ---: |
| Mac ARM64 CPU | -6.572257 | 11.894717 | 0.9924 |
| Mac ARM64 Metal | -6.572245 | 11.894703 | 0.9924 |
| Mac x86-64 CPU under Rosetta | -6.572248 | 11.894711 | 0.9924 |
| Ubuntu ARM64 CPU in Lima | -6.572220 | 11.894703 | 0.9924 |
| Ubuntu x86-64 CPU under QEMU in Lima | -6.572256 | 11.894709 | 0.9924 |

Each environment completed enrollment, rejected a duplicate alias, accepted the same-source login and rejected the synthetic control. The stationary response and reused challenge failed, and a digitally rotated response passed. Each of the four OS/architecture environments also passed the 20 existing transaction regression tests. The two detector scores alone cannot establish decision parity near a threshold or accuracy on a population.

The emulated Linux run used Ubuntu’s signed QEMU package and signed Ubuntu Base amd64 image inside the ARM64 guest. An initial attempt with guest procfs mounted in the x86 root caused QEMU to crash at interpreter startup. With procfs omitted, the x86 pip installer, PyTorch imports and application ran. CPU feature detection and NNPACK issued warnings. Intel-coded PyTorch also issued an NNPACK warning under Rosetta. These runs establish execution of the selected binaries under translation. Measure latency and hardware-specific kernels on native systems. [Full-precision results and toolchain digests](../results/platforms/verification.json)

## Devices and release criteria

`DFA_DEVICE=cpu` uses CPU everywhere. `mps` requests the Metal backend for Community Forensics. `cuda` requests NVIDIA CUDA for that detector and requires the matched cu121 torch/torchvision kit and a compatible NVIDIA device and driver already present on the target. `auto` checks CUDA, then MPS, then CPU. An explicit unavailable backend fails the setup check. MTCNN, FaceNet and the incumbent detector continue to use CPU. No autocast, quantization or threshold adjustment is used. Always repeat setup verification after a device change and restart the server. [PyTorch build pairs](https://pytorch.org/get-started/previous-versions/) · [MPS backend](https://docs.pytorch.org/docs/stable/notes/mps.html)

The smoke test uses exactly two public images. From the verified official test shard 0, take the first encoded image of each class without re-encoding. The script checks both SHA-256 values before creating a temporary enrollment. Run `python research/platforms/smoke.py REAL_FILE SYNTHETIC_FILE` with the target environment, followed by `python research/integration/test_transactions.py` and `python research/platforms/test_devices.py`. An augmented version of the same real photograph is a positive software control. The directed rotation is a digital challenge control. Neither constitutes a fresh participant trial. [Dataset and split](DATASETS.md)

Before publishing a platform support claim, repeat these checks on native Intel Mac, native Linux x86-64, Windows x86-64 and a compatible physical NVIDIA runner as applicable. Record operating system, CPU/GPU, driver, package builds, actual scores and failure messages. Assess near-threshold decisions on a larger fixed panel before adopting any accelerator by default. The submitted milestone remains the historical record.
