# Datasets

## 140k Real and Fake Faces

Xhlulu assembled 70,000 FFHQ/Flickr photographs and 70,000 images sampled from Bojan’s collection of StyleGAN-generated faces. The author resized faces to 256 pixels and supplied train, validation and test folders. The original Kaggle archive is version 2. Its SHA-256 is `ddaec55d781628e9f356543aa05c4946c3e6670b9232998b538579332ce6929f`. [Original dataset](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces)

| Official folder | Real | Fake | Baseline use |
|---|---:|---:|---|
| train | 50,000 | 50,000 | Count only |
| valid | 10,000 | 10,000 | Count only |
| test | 10,000 | 10,000 | Paired inference |

Counts above come from the archive’s image entries. Every test path was checked against the official CSV. **Kaggle uses 1 for real and 0 for fake.** The historical parquet mirror and project metrics use **0 for real and 1 for fake**. We anchored the conversion to the named folders and CSV class strings, then matched the full multiset of image SHA-256 digests within each class against the mirror. All 20,000 entries matched.

The historical sampler used the test parquet shards. Its mirror revision was available in the local Hugging Face cache, but only the revision pointer was present. The current run keeps test data in the ignored project cache. Filenames and hashes identify research inputs in the public-format result tables. The original numeric image ID identifies a source image and provides no established cross-image person identity. [Pinned mirror](https://huggingface.co/datasets/RajuFace/140k-Real-and-Fake-Faces/tree/1f99c8e831601e3a300dd3de670df23384a9be6c) · [Test manifest](../results/validation/manifest.csv)

### Licensing

Kaggle labels the combined archive “Other (specified in description)”. The description credits both upstream sources. NVIDIA licenses the FFHQ dataset collection under CC BY-NC-SA 4.0 and documents separate, varying licenses for individual Flickr photos. The checked sources did not establish a single redistribution license covering every generated image. Raw dataset images are kept locally outside tracked results. [Kaggle description](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces) · [NVIDIA license notes](https://github.com/NVlabs/ffhq-dataset#licenses)

## Additional evidence

The subsequent detector study used the official training and validation splits. Its cross-split similarity checks covered all 140,000 images. After exclusions, 88,835 training examples remained and validation contributed 9,452 calibration and 9,451 comparison images. The official test set supplied no model-selection scores. [Development protocol](DETECTOR_DEVELOPMENT.md) · [Split and duplicate counts](../results/development/duplicates.json)

The independent diffusion-face sample comes from Chen et al.’s DiffusionFace. The fixed design selected 1,000 real images and 500 images each from ADM and Stable Diffusion 2.1, before overlap removal. The Zenodo records list CC BY 4.0, and the authors specify research-only use. The raw images are retained privately for reproducibility. [DiffusionFace authors](https://github.com/Rapisurazurite/DiffFace) · [Real and ADM archives](https://zenodo.org/records/10865300) · [Stable Diffusion archives](https://zenodo.org/records/10865065)

The demo uses three pre-existing project enrollment images. Five separately generated portraits have known synthetic provenance. The four contact-sheet tiles are numbered in reading order. These controls are separate from Kaggle. The original report calls the probe a photograph, so its detector score alone cannot label it synthetic. [Generated controls](../results/generated_faces.csv) · [Original report, sanitized](reports/Project3.pdf)

Fang, Huber and Damer’s SynthASpoof illustrates physical recapture of printed and displayed synthetic images. The public sample figure is a PNG. Access to the full research dataset requires a request to the authors. The project reviewed the documentation and scored no SynthASpoof images. [Authors’ repository](https://github.com/meilfang/SynthASpoof)
