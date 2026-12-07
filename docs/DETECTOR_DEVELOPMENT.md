# Detector development

## Protocol fixed before candidate scoring

The application, interface and archived benchmark stay frozen. A verified local snapshot is stored in `.runtime/development/baseline.zip`. Its inventory includes the original source, protocol, predictions, documentation and results. [Snapshot checksums](../results/development/baseline-files.json)

Use Kaggle v2 train for fitting and valid for calibration and comparison. Use official test images only for cross-split duplicate detection. Build connected components of identical bytes or 64-bit DCT perceptual hashes within Hamming distance four. Prefer official test, then validation, then train when removing overlaps. Keep a single representative of each component, excluding conflicting-label components. This catches many resized or mildly recompressed copies and does not identify every related image or person.

Split cleaned validation deterministically within class into two halves. Use the first half to fit scalar Platt calibration and lock operating points at 1% and 5% empirical false positives among real images. Compare models on the second half. Synthetic is positive. Report ROC-AUC, F1 at calibrated probability 0.50, achieved FPR and FNR at both locked thresholds, Brier score and ten-bin expected calibration error. For crop variants record failure coverage separately. Compare a single-image RGB baseline, Community Forensics and the Organika SDXL detector under whole-frame, tight and padded crop views. Padding expands each box dimension by 20% in total, clipped to the frame. Evaluate frozen CLIP and DINOv2 whole-frame and padded-crop features with logistic regression, boosted trees and a one-hidden-layer neural classifier. Use one specified configuration per head, without a test-driven parameter search.

Rank validation candidates by lowest FNR at the 1% operating point among those achieving ≤1.5% comparison FPR. Use ROC-AUC and then lower latency for ties. A useful development target is ≥90% synthetic recall at that operating point and batch-one median latency ≤100 ms on this Mac. These are working engineering targets. A validation win alone does not authorize changing the app. Consider fine-tuning only if pretrained/frozen results leave the development target unmet.

**Reserved external evaluation.** Chen et al.’s DiffusionFace research release uses diffusion-based face forgeries. Reserve the authors’ Zenodo records 10865300 and 10865065 for the final, locked generalization study. Exclude overlap with development before that evaluation. Keep external labels and scores out of fitting, calibration and candidate selection. Even an external still-image result only covers the sources actually represented. [Authors’ release](https://github.com/Rapisurazurite/DiffFace)

## Preprocessing audit

The current ViT receives the full RGB frame in the historical benchmark and a tight MTCNN box in photo login. The FaceNet `margin=12` belongs to its standardized 160-pixel identity tensor. It adds **zero** context to the separate ViT crop. The detector bilinearly warps the crop to 224×224, rescales by 1/255 and normalizes with per-channel mean and standard deviation 0.5. A non-square crop changes aspect ratio. Background, hair and image-boundary evidence also change. The baseline's training card describes a curated real/fake collection without a public item manifest. Its training overlap with these faces is unknown. [Baseline models](MODELS.md)

Use each alternative’s own processor and verify its actual configuration. The Community Forensics conversion specifies shortest-side resize to 440, center crop to 384 and CLIP normalization. Its single logit is fake-positive. Organika was fine-tuned on Wikimedia photographs and SDXL generations conditioned on captions, with non-commercial weights. Its training distribution differs from StyleGAN faces. Community Forensics is peer-reviewed; the chosen Hugging Face artifact is a third-party conversion of the authors’ checkpoint. Frozen-feature experiments follow the principle studied by Ojha et al., with different backbones/heads and explicit local evaluation. [Community Forensics](https://arxiv.org/abs/2411.04125) · [Conversion card](https://huggingface.co/buildborderless/CommunityForensics-DeepfakeDet-ViT) · [SDXL detector](https://huggingface.co/Organika/sdxl-detector) · [Ojha et al., CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Ojha_Towards_Universal_Fake_Image_Detectors_That_Generalize_Across_Generative_Models_CVPR_2023_paper.html)

For a one-time external check following model lock, preselect 1,000 real images from Real.tar, 500 from ADM.tar and 500 from stable_diffusion_v_2_1_text2img_p0g5.tar by the smallest SHA-256 of archive member names. Use original image bytes and remove cross-dataset/within-holdout near duplicates by the same pHash rule before scoring. Keep the other DiffusionFace sources in reserve. These three sources do not cover swaps or physical presentations.

For ranking across views, a failed face crop is an operational rejection. It counts toward the real-image FPR limit. Report conditional FNR/FPR among scored images as well. Calibration thresholds are in the original fake-positive logit direction, and a negative fitted calibration slope is replaced by a constant class prior. The primary AUC uses the original ranking. The two halves of validation are never pooled for threshold selection.

## Artifacts and implementation checks

The Kaggle archive matches the original baseline run’s SHA-256. Model files were retrieved in the isolated guest, pinned by repository revision and verified against Hugging Face Git blob IDs or LFS SHA-256 values. The transferred model bundles contain JSON configuration, model cards and safetensors weights. The official PyPI XGBoost 2.1.4 arm64 wheel was verified against SHA-256 `523db01d4e74b05c61a985028bde88a4dd380eadc97209310621996d7d5d14a7` and installed offline under the ignored experiment cache. The app environment was not upgraded. [Source lock](../results/development/sources.json)

| Backbone | Provenance and input | Experimental output |
|---|---|---|
| OpenCLIP ViT-B/32 | LAION-2B English subset, MIT model card. Bicubic shortest side 224, center crop 224, CLIP mean/std. | L2-normalized 512-dimensional projected image embedding. |
| DINOv2-S/14 | Self-supervised visual backbone from Meta, Apache-2.0. Bicubic shortest side 256, center crop 224, ImageNet mean/std. | L2-normalized 384-dimensional final CLS token. |
| Community Forensics | Converted CVPR 2025 research checkpoint. The card reports training across 4,803 generators. Bicubic shortest side 440, center crop 384, CLIP mean/std. | Single fake-positive logit. |
| Organika SDXL | Wikimedia–SDXL pairs, based on the umm-maybe detector. Non-commercial license. Bicubic warp to 224×224, ImageNet mean/std. | Index 0 artificial minus index 1 human logit. |
| Incumbent | Same detector revision as baseline. Bilinear warp to 224×224, mean/std 0.5. | Index 1 Deepfake minus index 0 Realism logit. |

All five paths use RGB and 1/255 rescaling. A deterministic non-square image checked custom preprocessing against the local Hugging Face processors. The largest absolute normalized-pixel difference was under 0.000001. A frozen model may have encountered related sources during pretraining. The model cards do not establish item-level independence from these datasets. [Processor check](../results/development/processor-checks.txt) · [OpenCLIP card](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K) · [DINOv2](https://arxiv.org/abs/2304.07193)

**Unsuccessful attempts.** DINOv2 on PyTorch 2.2.2 Metal initially stopped at its unsupported bicubic positional-embedding interpolation. The repeated smoke test passed with PyTorch’s CPU fallback for that operator. XGBoost’s first fit inside the PyTorch process terminated in libomp. The revised runner fits the same boosted-tree configuration in a separate Python process, exports native JSON and verifies decision margins against the official library across all eligible validation examples. Neither change modifies global libraries or host security settings.

## Reproduction

Use the project virtual environment and run from the repository root. Cache the official Kaggle zip and the four model directories under `.runtime/development/` using the guest acquisition script. Use only its pinned revisions and verify transferred bytes against the source lock. Install the verified XGBoost wheel into `.runtime/development/packages` with offline dependency resolution. GPU inference needs the local Apple Metal device. Experiments use float32 throughout. Single-run completion markers and feature arrays belong together; start a fresh cache and result directory when changing any configuration.

```sh
.venv/bin/python research/development/inventory.py
.venv/bin/python research/development/boxes.py
.venv/bin/python research/development/check_processors.py
sh research/development/run_features.sh
for view in whole pad tight; do
  for alias in clip dino baseline community sdxl; do
    case "$view/$alias" in tight/clip|tight/dino) continue;; esac
    .venv/bin/python research/development/heads.py "$alias" "$view"
  done
done
.venv/bin/python research/development/encoding_audit.py
.venv/bin/python research/development/crop_audit.py
.venv/bin/python research/development/face_gate.py
.venv/bin/python research/development/paired_views.py
.venv/bin/python research/development/check_baseline.py
sh research/development/run_profiles.sh
.venv/bin/python research/development/lock_candidate.py
# In the guest, reserve_external.py prints the external ZIP SHA-256.
# After copying the ZIP, use that exact digest for verification.
.venv/bin/python research/development/verify_transfer.py "$GUEST_ZIP_SHA256"
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python research/development/external.py
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python research/development/robustness.py
.venv/bin/python research/development/operating_points.py
.venv/bin/python research/development/plot_results.py
.venv/bin/python research/development/report.py
.venv/bin/python research/development/verify_results.py
.venv/bin/python research/development/verify_holdout.py
```

The linear probe standardizes training features and uses L2 logistic regression with C=1. The tree probe uses 160 histogram-boosted trees of maximum depth five, learning rate 0.08, row/column fractions 0.9/0.8. The neural probe standardizes training features and uses 128 GELU units, 10% dropout, 12 epochs, batch size 512, AdamW at 0.001 and weight decay 0.01. Seed 314159 fixes the trainable heads. Each preprocessing view has its own fitted head. Per-image validation logits, labels and calibrated scores are in the candidates directory. [Validation predictions and configurations](../results/development/candidates/) · [Experiment scripts](../research/development/)

The locked candidate also receives a post-selection processing check on 500 real and 500 fake comparison images, chosen by ascending source hash within class. Apply JPEG quality 95, JPEG quality 80 and bicubic downscale to 128 then upsample to the original size. Use the original thresholds throughout, with no selection from these diagnostic results.

The similarity filter is intentionally conservative for aligned portraits. It removed 10,766 training fakes and 399 training reals. The largest connected group had 424 images, and 263 components had conflicting labels. Transitive grouping can combine distinct faces and changes the post-filter class balance. A perceptual match is evidence of visual similarity, not proof of common identity. [Detailed exclusions](../results/development/duplicate-audit-details.json)

The tight view uses PIL’s bounding-box crop, matching the app even for edges extending outside the image. The padded view clips its expanded box to the frame. The research extractor caches qualifying MTCNN boxes in batches, with the original 0.95 face-confidence and exactly-one-face rules. The batch-one latency path repeats actual detection. [Original decision logic](../face_utils.py)

The operating-point table gives the all-attempt confusion matrix, precision, recall, F1, accuracy, FPR and FNR for four fixed thresholds. Its 95% Wilson intervals reflect image-sampling uncertainty under independence. Related capture sources, possible training overlap and candidate selection add uncertainty outside these intervals. [Operating points](../results/development/operating-points.csv)

All 107,738 retained development images share the same final JPEG quantization tables, 4:2:0 chroma subsampling, RGB mode and 256×256 dimensions. Comparison-set median file size was 28,725 bytes for real faces and 28,060.5 bytes for synthetic faces. The final container format offers no simple class distinction here. Differences in source capture, earlier compression or resizing may still survive in the pixels. [Encoding audit](../results/development/encoding-audit.json)

For acquisition, run the project-authored `acquire.py` and `reserve_external.py` inside the disposable, mount-free guest. The latter checks the published MD5 for each full tar and records its SHA-256. It selects the smallest SHA-256 values of member names and preserves each selected image byte-for-byte. ZIP packaging timestamps can change across runs. Compare member names and image hashes for a reproduction and compare the guest/host ZIP hashes for each individual transfer. [Source archives](../results/development/external-sources.json) · [Selected member hashes](../results/development/external-provenance.csv)
