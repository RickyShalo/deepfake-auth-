# Platform compatibility

Use **64-bit CPython 3.11** and a fresh virtual environment. The classroom station runs the login models on CPU. Installation needs internet access to fetch packages and default model files. Review the [asset terms](ASSETS.md) before downloading. The [project overview](../README.md) explains what the demo measures.

## 1. Create the environment

Open a terminal at the repository root. Use the commands for your shell.

| Platform | Create | Activate |
| --- | --- | --- |
| macOS or Linux, Bash or Zsh | `python3.11 -m venv .venv` | `source .venv/bin/activate` |
| Windows, Command Prompt | `py -3.11 -m venv .venv` | `.venv\Scripts\activate.bat` |
| Windows, PowerShell | `py -3.11 -m venv .venv` | `.\.venv\Scripts\Activate.ps1` |

If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of `python` below. Leave the execution policy in place. On Linux, install the matching Python 3.11 virtual environment package if your distribution packages it separately. Use a private temporary directory on a filesystem supporting hard links for enrollment, such as NTFS on Windows.

## 2. Install and verify

**Windows x64 and Linux x86-64 only.** Install the CPU builds of PyTorch first. Skip this command on macOS.

```sh
python -m pip install --no-deps --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu -c requirements.txt torch torchvision
```

**All three platforms** use the following commands.

```sh
python --version
python -m pip install --only-binary=:all: -r requirements.txt
python -m pip check
python setup.py --models
python setup.py --check
python -B research/platforms/check_cpu.py
python -B -m research.phase8 --check-login
```

Confirm Python reports 3.11 before installing. The installer uses the four model records in the [download manifest](install-macos-arm64-cp311.txt) on every platform. Pip selects platform-specific packages. Setup checks model hashes, including the MTCNN files bundled with facenet-pytorch. Keep the same PyTorch cache when launching. If you set `TORCH_HOME`, set it before model preparation and again in any new terminal.

Stop on a digest mismatch or an unavailable pinned wheel. Check the model source, interpreter and processor architecture before retrying. Keep the version and integrity checks intact.

The CPU smoke test runs Community Forensics on a gray image, FaceNet on a zero tensor and page checks on a temporary loopback port. The login check loads the classroom app and checks its pages without opening a camera. An observer check skipped during this command is expected.

## 3. Run the station

```sh
python -B -m research.phase8
```

Open `http://127.0.0.1:5088/` on the same computer. If that port is occupied, add `--port 5089` and change the browser address to match. Keep the server running between enrollment and verification. Stop with Ctrl-C to close the station and remove its temporary accounts on normal shutdown.

Only use the camera with consent and permission from the browser and operating system. Missing research assets leave the preview unavailable. Follow the [preview instructions](PHASE8.md) before running `python -B -m research.phase8 --check` for the full station.

## GitHub Actions and test scope

The Python 3.11 compatibility workflow targets macOS, Ubuntu and Windows on the public project. It supports pushes to `main` and manual dispatch. Check each job for the release under review. The workflow uses read-only repository permissions, checks the CPU login and optional OpenCV import, and runs Python and Node tests with constructed inputs. Ubuntu also exercises the interface in headless Firefox with a simulated camera.

For camera-free controller tests, use Node.js 22 or later. The second command also requires Firefox and the prepared Python environment.

```sh
node --test research/milestone/check_capture.js research/integration/check_enrollment.js research/integration/check_pose.js
node research/integration/browser.mjs
```

These checks cover software behavior. They cannot establish recognition accuracy, physical replay resistance, actual webcam behavior or performance on other processor architectures. The hosted jobs do not exercise private observer weights or require participant data.
