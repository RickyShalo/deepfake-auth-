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

The offline files belong at `.runtime/development/community/`. For a fresh install, run the project-authored [three-file acquisition script](../research/milestone/acquire_community.py) inside the independent, mount-free Lima guest to obtain the pinned files in `/tmp/dfa-community/`, return the verified files to that directory, and provide the cached VGGFace2 checkpoint listed in the baseline weights manifest. The research fallback also requires the pinned incumbent in the local Hugging Face cache. Set `DFA_DETECTOR=incumbent` before starting the app to select it. CPU is the default. `DFA_DEVICE=mps` selects the local Metal device for Community Forensics. [Source lock](../results/development/sources.json) · [Operating point](../results/development/locked.json) · [Identity weight digests](../results/validation/weights.json)

### Offline installation

1. Prepare a local Python 3.11, uv and a locally available cache of compatible wheels for `requirements.txt`. Keep the original research environment intact. Use `UV_CACHE_DIR` to point uv at a project-owned cache when appropriate.
2. Supply the three Community Forensics files above and the VGGFace2 file `20180402-114759-vggface2.pt` under the installed Torch cache’s `checkpoints/` directory (a sibling of `hub/`). MTCNN’s three weight files come with the pinned facenet-pytorch wheel. The optional incumbent requires the exact pinned snapshot already present in the Hugging Face cache. The existing [weight manifest](../results/validation/weights.json) supplies the expected digests.
3. From the checkout run `python3 setup.py`. It creates or reuses a local Python 3.11 environment, installs cached wheels offline with Python downloads disabled, checks all direct pins, and loads the digest-verified models. With an existing pinned environment, run its interpreter with `setup.py --check`. Set `DFA_DETECTOR=incumbent` on that check to verify the fallback. A missing cache or a failed digest is a setup error. External artifact acquisition stays in the independent guest.
