# Deepfake Auth

Deepfake Auth is a local Flask research prototype for face login. Community Forensics screens the whole image, MTCNN locates the face, and FaceNet compares it with the enrolled template. Live login adds a randomized head-tilt challenge. Original project by Jaedon, Raphael and Michael. [Functional Prototype submission and model citations](docs/SUBMISSION.md) · [42-second demo](demo/experimental-milestone.mp4)

For CPU, Metal and CUDA installation options, tested platforms, offline kit manifests and the Windows VM trial procedure, see the [platform guide](docs/PLATFORMS.md).

## First-time setup on Apple Silicon

Start in a fresh checkout with native ARM64 CPython 3.11, uv, and a project-only Lima guest for downloads. The wheel set targets macOS 14 or later. The independent audit ran on macOS 26.4. It started with empty caches. The host also uses the standard macOS OpenSSH and `shasum` tools. [Set up the isolated guest](docs/MODELS.md#isolated-download-guest)

**1. Download and verify the public files in the guest.** Run this block on the Mac from the repository root after starting the guest in the linked guide. The manifest lists the exact filename, source URL and SHA-256 for each of the 46 pinned packages, the transitive dependency `six`, three Community Forensics files and the FaceNet checkpoint. MTCNN’s weights come with the facenet-pytorch wheel. [Verified manifest](docs/install-macos-arm64-cp311.txt) · [Upstream FaceNet VGGFace2 checkpoint](https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt)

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

Open `http://127.0.0.1:5000/`. Enroll an alias with at least three distinct photographs, then choose **Open live camera login**. **Photo login · testing only** checks one image without liveness. The published demonstration plays directly. Recreating its exact scores requires the original private enrollment and probe images. [Architecture](docs/ARCHITECTURE.md) · [Privacy](docs/SECURITY.md) · [Trial workflow](docs/PHYSICAL_TRIALS.md)

## Verified results

The combined code accepted a separate archived probe (raw logit −5.862835, cosine 0.8055) and screened out three fixed StyleGAN images. A different generated portrait passed the detector and failed identity matching. All 20 archived functional transactions reproduced their decisions, scores and displayed messages. [Integration results](docs/INTEGRATION.md)

The detector flagged 26/989 real images on the independent external set (2.63%). At JPEG quality 80 it missed 209/500 synthetic diagnostic images. Physical presentation evidence is reported privately. The prototype has no production security validation. [Benchmark comparison](docs/IMPLEMENTATION_COMPARISON.md) · [Corruption study](docs/ROBUSTNESS.md) · [Limitations](docs/LIMITATIONS.md)

[Dataset provenance](docs/DATASETS.md) · [Evaluation methods](docs/METHODOLOGY.md) · [Historical baseline](docs/RESULTS.md) · [Research references](docs/references.md) · [Changelog](docs/CHANGELOG.md)
