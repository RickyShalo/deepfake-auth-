# Models and decision rules

The table describes the running application. Offline candidates, processor checks, training provenance and validation-only thresholds are recorded in the [detector study](DETECTOR_DEVELOPMENT.md).

| Stage | Implementation and fixed decision |
|---|---|
| Face localization | facenet-pytorch 2.6.0 MTCNN, 160-pixel output, margin 12, default post-processing. Keep detections with confidence ≥0.95 and require exactly one. The application extracts its standardized tensor and crops the original RGB image using the retained box. |
| Experimental prototype screen | Community Forensics ViT-S, one raw fake-positive logit. Reject at ≥5.499437332153321. Input is the original RGB frame. |
| Incumbent research fallback | prithivMLmods/Deep-Fake-Detector-v2-Model, a ViT base with 16-pixel patches. The classifier maps index 0 to Realism and index 1 to Deepfake. Apply softmax and select Deepfake by label. A score ≥0.50 rejects the photo. |
| Identity | facenet-pytorch InceptionResnetV1, VGGFace2 weights, evaluation mode. Use cosine similarity to the normalized mean enrollment embedding. Accept at ≥0.60. |
| Optional research gates | Yaw starts within ±0.15 eye-distances and requires a directed change ≥0.25. Optional frame-pair cosine must reach 0.50. Both frames must still match enrollment at 0.60. [Configuration](INTEGRATION.md#research-settings) |
| Head roll | Calculate eye-line angle from the two MTCNN eye landmarks. The starting-angle and motion rules are described in [Architecture](ARCHITECTURE.md). |

The original benchmark sends the entire RGB image to the ViT. The incumbent application configuration sends the bounding-box crop. The shared ViT processor bilinearly resizes its input to 224×224, rescales channels by 1/255 and normalizes each with mean 0.5 and standard deviation 0.5. Consequently these paths can score the same image differently with identical weights.

The offline run used detector revision `3a99ae26f52c7ac7c3a53103b6cf3a8b617f7093`, PyTorch 2.2.2, torchvision 0.17.2, Transformers 4.44.2 and Pillow 10.2.0. Model config identifies the base as `google/vit-base-patch16-224-in21k`. The app originally specified the repository name without a revision. Its historical weights cannot be established from that code alone. [Recorded runtime](../results/validation/protocol.json) · [Weight digests](../results/validation/weights.json)

The project chose pretrained components to evaluate identity and synthetic-image screening without training on the project’s test inputs. The detector card identifies its training set only generally. Independence of this benchmark from the model provider’s training images is unknown. Softmax values are used as scores. Calibration for authentication risk remains unmeasured. [Model card](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model/blob/3a99ae26f52c7ac7c3a53103b6cf3a8b617f7093/README.md)

## Verified local experimental weights

The running prototype uses the Park and Owens CVPR 2025 detector through the pinned buildborderless conversion at revision `ac6ee457bea904a373065754107451793b56db00`. The weight SHA-256 is `275ba982236ddd6afddf7131f8133e89f537574b964cf8fa5825b4956d741692`. The runtime verifies the safetensors file, model configuration and preprocessing JSON against the study lock before loading them offline. The verified processor specifies bicubic shortest-edge resize to 440, a centered 384×384 crop, RGB rescaling by 1/255 and CLIP mean and standard deviation. The gate compares its single logit directly with the locked threshold, at full precision. A logit can be negative. It is not a percent chance of a genuine login.

CPU is the default. Community Forensics optionally accepts `DFA_DEVICE=mps`, `cuda` or `auto`. Native Metal and CPU have measured controls. CUDA still requires hardware validation. [Device and platform details](PLATFORMS.md) [Source lock](../results/development/sources.json) · [Operating point](../results/development/locked.json)

### Offline installation

The [offline procedure](#offline-installation-on-apple-silicon) installs the default CPU configuration from an empty package cache. Its wheel manifest is specific to CPython 3.11 on Apple Silicon. The app finds the identity checkpoint at `$TORCH_HOME/checkpoints/20180402-114759-vggface2.pt`. Its expected SHA-256 is `281cebca8662831adb987a874bdcb36e73f5b1c6dc5ee5878f305e985625d99b`. Community Forensics reads its three pinned files from `.runtime/development/community/`. [Upstream FaceNet release](https://github.com/timesler/facenet-pytorch/releases/tag/v2.2.9) · [Model digest records](../results/validation/weights.json)

The optional incumbent configuration uses the Hugging Face snapshot of `prithivMLmods/Deep-Fake-Detector-v2-Model` at revision `3a99ae26f52c7ac7c3a53103b6cf3a8b617f7093`. An existing verified snapshot can be checked offline with `DFA_DETECTOR=incumbent .venv/bin/python setup.py --check`. The default installation needs only Community Forensics and the identity weights.

### Isolated download guest

Start with a local checkout and trusted host prerequisites. The audit used native Python 3.11.17, uv 0.13.1, a separate Lima 2.0.3 distribution and a local Ubuntu 24.04 ARM64 cloud image. For a new course Mac, obtain the native Python installer or standalone interpreter, uv and the complete Lima distribution from the administrator or approved offline media. Use the supplied binaries on your PATH and keep Lima’s adjacent `share` and `libexec` directories. Obtain the Ubuntu image and its independently authenticated SHA-256 from the same trusted provisioning process. Package and model acquisition then runs inside the guest. [Python releases](https://www.python.org/downloads/macos/) · [uv release](https://github.com/astral-sh/uv/releases/tag/0.13.1) · [Lima release](https://github.com/lima-vm/lima/releases/tag/v2.0.3) · [Ubuntu cloud images and signed checksums](https://cloud-images.ubuntu.com/releases/noble/)

From the repository root, set the following variables to the absolute paths on the Mac. The example matches the supplied project layout. The digest shown is for the image used in the audit. For a different Ubuntu build use the digest authenticated for that particular image. The guest needs standard Ubuntu `curl`, OpenSSH and coreutils.

```sh
export DFA_LIMACTL="$PWD/.runtime/lima/bin/limactl"
export DFA_IMAGE="$PWD/.runtime/images/ubuntu-24.04-arm64.img"
export DFA_IMAGE_SHA256=a40713938d74aaec811f74cb1fa8bfcb535d22e26b2a0ca1cc90ad9db898feb9
export LIMA_HOME="$(mktemp -d /private/tmp/dfa-kit.XXXXXXXX)"
(
  set -eu
  python3.11 -c 'import platform, sys; assert platform.machine() == "arm64" and sys.version_info[:2] == (3, 11)'
  uv --version
  "$DFA_LIMACTL" --version
  printf '%s  %s\n' "$DFA_IMAGE_SHA256" "$DFA_IMAGE" | shasum -a 256 -c -
  cat > "$LIMA_HOME/kit.yaml" <<YAML
vmType: vz
arch: aarch64
cpus: 2
memory: 2GiB
disk: 8GiB
images:
- location: "$DFA_IMAGE"
  arch: aarch64
  digest: sha256:$DFA_IMAGE_SHA256
mounts: []
ssh:
  localPort: 60428
  loadDotSSHPubKeys: false
  forwardAgent: false
  forwardX11: false
propagateProxyEnv: false
containerd:
  system: false
  user: false
portForwards:
- guestPortRange: [1, 65535]
  proto: any
  ignore: true
YAML
  "$DFA_LIMACTL" start --tty=false --name=kit "$LIMA_HOME/kit.yaml"
)
```

Keep this terminal open for the installation commands below so `LIMA_HOME` still identifies the dedicated SSH configuration. Port 60428 must be available on loopback. After the Mac verifies the returned files, stop and delete this disposable guest with `"$DFA_LIMACTL" stop kit && "$DFA_LIMACTL" delete kit`. Remove its dedicated temporary home and SSH keys after confirming its path. The verified install kit stays in the checkout’s ignored `.runtime/` directory.

## Offline installation on Apple Silicon

Start in a fresh checkout with native ARM64 CPython 3.11, uv, and a project-only Lima guest for downloads. The wheel set targets macOS 14 or later. The independent audit ran on macOS 26.4. It started with empty caches. The host also uses the standard macOS OpenSSH and `shasum` tools. [Set up the isolated guest](#isolated-download-guest)

**1. Download and verify the public files in the guest.** Run this block on the Mac from the repository root after starting the guest in the linked guide. The manifest lists the exact filename, source URL and SHA-256 for each of the 46 pinned packages, the transitive dependency `six`, three Community Forensics files and the FaceNet checkpoint. MTCNN’s weights come with the facenet-pytorch wheel. [Verified manifest](install-macos-arm64-cp311.txt) · [Upstream FaceNet VGGFace2 checkpoint](https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt)

```sh
(
  set -eu
  cfg="${LIMA_HOME:?Start the dedicated kit guest first}/kit/ssh.config"
  guest() { ssh -F "$cfg" -o ForwardAgent=no -o ClearAllForwardings=yes lima-kit "$@"; }
  manifest="$PWD/docs/install-macos-arm64-cp311.txt"
  guest 'umask 077; mkdir -p /tmp/dfa-kit && cat > /tmp/dfa-kit/manifest' < "$manifest"
  guest 'set -eu
    cd /tmp/dfa-kit
    test -z "${SSH_AUTH_SOCK:-}${HTTP_PROXY:-}${HTTPS_PROXY:-}${ALL_PROXY:-}${http_proxy:-}${https_proxy:-}${all_proxy:-}"
    if grep -Eq " (9p|virtiofs|fuse.sshfs) " /proc/mounts; then exit 1; fi
    while read -r digest file url; do
      mkdir -p "$(dirname "$file")"
      curl -fsSL --proto "=https" --proto-redir "=https" --retry 3 "$url" -o "$file.part"
      printf "%s  %s\n" "$digest" "$file.part" | sha256sum --check --status
      mv "$file.part" "$file"
    done < manifest'
  kit="$PWD/.runtime/offline-kit"
  mkdir -p "$kit"
  scp -q -r -F "$cfg" -o ForwardAgent=no -o ClearAllForwardings=yes \
    lima-kit:/tmp/dfa-kit/wheels lima-kit:/tmp/dfa-kit/community lima-kit:/tmp/dfa-kit/torch "$kit/"
  awk '{print $1 "  " $2}' "$manifest" > "$kit/SHA256SUMS"
  (cd "$kit" && shasum -a 256 -c SHA256SUMS)
  mkdir -p .runtime/development/community
  cp "$kit/community/"* .runtime/development/community/
)
```

**2. Install offline and run.** Continue after all 51 files verify on the Mac. The setup creates `.venv`, checks the package versions and loads both models. Keep `TORCH_HOME` set when launching from a new shell so FaceNet can find the checkpoint.

```sh
export TORCH_HOME="$PWD/.runtime/offline-kit/torch"
export UV_FIND_LINKS="$PWD/.runtime/offline-kit/wheels" UV_NO_INDEX=1 UV_OFFLINE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python3.11 setup.py && .venv/bin/python app.py
```
