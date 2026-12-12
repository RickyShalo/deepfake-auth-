# Models, data and permissions

This release provides project source and aggregate findings. It excludes model files, participant media, biometric vectors, enrollment templates, private trials and per-observation results. Third-party licenses cover different materials. A license on an implementation does not establish rights to its training data, weights or the people depicted.

## What a new installation needs

| Use | Source and scope |
| --- | --- |
| Login localization and identity | [facenet-pytorch](https://github.com/timesler/facenet-pytorch) provides MIT-licensed code and supplies MTCNN through the package. Setup retrieves the InceptionResnetV1 weights trained on [VGGFace2](https://arxiv.org/abs/1710.08092). The team uses pretrained identity features and computes a local enrollment template. |
| Login synthetic-image screen | Park and Owens, [Community Forensics](https://github.com/JeongsooP/Community-Forensics), CVPR 2025. The authors' code is MIT-licensed. The [third-party ViT-S conversion](https://huggingface.co/buildborderless/CommunityForensics-DeepfakeDet-ViT) lists MIT on its card. The [training collection](https://huggingface.co/datasets/OwensLab/CommunityForensics) has separate terms. The team calibrated the operating point. |
| Optional research camera | OpenCV Zoo provides [YuNet detection](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE) under MIT and [SFace recognition](https://github.com/opencv/opencv_zoo/blob/main/models/face_recognition_sface/LICENSE) under Apache 2.0. The preview needs the specified ONNX files and a matching native OpenCV installation. |
| Team observer | The corrected configuration and three trained heads require a separately authorized copy. The team fitted these small models on FRMDB and VidTIMIT development observations with frozen visual encoders. The original training data are unnecessary for replay. |
| Quantum comparison | The local statevector simulation uses the preview's SFace measurements. It requires no hardware account, hosted service or separate learned model. |

Follow the [installation instructions](../README.md) to obtain the default login assets. Setup verifies the downloaded model files against pinned digests. A matching digest verifies file identity only. Review the provider's terms before downloading or reusing an asset.

For the optional [preview setup](PHASE8.md), keep the ONNX models under `.runtime/phase7/models/` and the trained configuration and heads under `.runtime/phase7_time/`. An unavailable or mismatched asset makes the observer unavailable. Login works independently. Do not substitute arbitrary checkpoints.

## Research sources and acknowledgments

No benchmark dataset is required for login. Offline studies can require separately authorized publisher archives, historical splits, fitted parameters and intermediate measurements. Source alone cannot reproduce every historical run. Pretraining overlap and cross-provider identity overlap remain uncertain.

### Identity and movement

- [FRMDB](https://github.com/airtlab/face-recognition-from-mugshots-database/blob/424e4895a0e01e473938db8117650f66e1b08eb5/readme.md) supplies posed views and walking videos for research and education. Respect the limits on publishing photographs. Contardo et al., [FRMDB: Face Recognition Using Multiple Points of View](https://pubmed.ncbi.nlm.nih.gov/36850537/), Sensors 23, 1939 (2023).
- [VidTIMIT](https://conradsanderson.id.au/vidtimit/) supplies recorded visits. Retain the original license notice with the data. C. Sanderson and B.C. Lovell, “Multi-Region Probabilistic Histograms for Robust and Scalable Identity Inference,” LNCS 5558, pp. 199–208 (2009).
- [MUCT](https://www.milbo.org/muct/) supplied lighting and landmark controls. Follow the [publisher's privacy instructions](https://github.com/StephenMilborrow/muct/blob/31ff0acb7fa77f316f8e490e6e299b889aa36bd0/README.txt). Keep images out of public pages.
- NICTA provided [ChokePoint](https://arma.sourceforge.net/chokepoint/) for noncommercial research. Retain the license with copies and derivatives. Y. Wong, S. Chen, S. Mau, C. Sanderson and B. C. Lovell, [Patch-based Probabilistic Image Quality Assessment for Face Selection and Improved Video-based Face Recognition](https://mlanthology.org/cvprw/2011/wong2011cvprw-patchbased/), IEEE CVPR Workshops, pp. 81–88 (2011).

### Image origin

- Xhlulu's [140k Real and Fake Faces](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces) combines FFHQ photographs and StyleGAN images. [NVIDIA's FFHQ terms](https://github.com/NVlabs/ffhq-dataset#licenses) distinguish the collection license from individual photo licenses and advise against use for facial recognition development. Keep these forensic comparisons separate from identity work. T. Karras, S. Laine and T. Aila, [A Style-Based Generator Architecture for Generative Adversarial Networks](https://arxiv.org/abs/1812.04948), CVPR 2019.
- Chen et al., [DiffusionFace](https://github.com/Rapisurazurite/DiffFace), provided a separate research-only detector benchmark. Follow the authors' restrictions alongside archive terms.
- [TAESD](https://huggingface.co/madebyollin/taesd) and [TAEF1](https://huggingface.co/madebyollin/taef1) supplied offline encode/decode controls. Check each model card before use. Neither is part of login.

For a demonstration, obtain consent before capture, keep the service local and use the temporary station. Keep all references, enrollment files, logs, model caches and trial records out of source control and public issues.
