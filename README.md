# Durian Harvest AI

### An Application for Supporting Durian Harvesting Based on Smartphone Images and Rind Color

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Kaggle](https://img.shields.io/badge/Kaggle-Tesla%20T4-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/)
[![ONNX](https://img.shields.io/badge/ONNX-Mobile%20Inference-005CED?logo=onnx&logoColor=white)](https://onnx.ai/)
[![Android](https://img.shields.io/badge/Android-Demo-3DDC84?logo=android&logoColor=white)](https://www.android.com/)
[![Status](https://img.shields.io/badge/Status-Graduation%20Thesis-17365D)](#project-status)

> **Vietnamese introduction.** Đây là repository giới thiệu đồ án tốt nghiệp *Ứng dụng hỗ trợ thu hoạch sầu riêng dựa trên ảnh smartphone và màu sắc vỏ*. Repository tập trung vào tài liệu chính thức, notebook thực nghiệm, kết quả quan trọng và bản cài đặt Android để giảng viên thuận tiện xem và đánh giá. Dataset, manifest, checkpoint và mã nguồn ứng dụng không được lưu tại đây.

## Quick access

| Item | Link |
|---|---|
| Final thesis report | [PDF](docs/Thesis_Report_Nguyen_Thi_My_Duyen_Nguyen_Thi_Thuy_Kieu.pdf) · [DOCX](docs/Thesis_Report_Nguyen_Thi_My_Duyen_Nguyen_Thi_Thuy_Kieu.docx) |
| Defense slides | [PDF](docs/Defense_Slides.pdf) |
| Code and data cross-check | [PDF](docs/Code_Data_Crosscheck.pdf) |
| Data and model notebooks | [notebooks/](notebooks/) |
| Experimental tables and figures | [results/](results/) |
| Android application | [Download APK](application/DurianHarvestMobile-standalone.apk) |

## Project overview

Durian maturity assessment from rind appearance is affected by illumination, viewpoint, scale and source-domain variation. This thesis develops a three-class image classification benchmark for **unripe**, **ripe** and **damaged** durians, then evaluates six visual backbones under one controlled Global-Local-Color protocol. A lightweight MobileNetV3-Large configuration is packaged as an offline-capable Android demonstration.

### Objectives

1. Build a traceable three-class benchmark and prevent leakage across train, validation and test groups.
2. Combine global appearance, local rind detail and handcrafted color-texture evidence.
3. Compare six backbones under the same data split, fusion head, training budget and checkpoint criterion.
4. Evaluate both global quality and robustness on the weakest data source.
5. Package a compact model for an Android field-recording prototype.

### Main contributions

- A cleaned benchmark of **11,793 ROIs in 7,402 groups** from three public sources.
- Group-aware splitting, SHA-based checks and a **20/20 PASS Integrity Gate**.
- A shared **Global-Local-Color** representation with a **216-dimensional color-texture descriptor**.
- A controlled six-backbone comparison using Accuracy, Balanced Accuracy, Macro-F1, worst-source BA, robust score and probability-quality metrics.
- Grouped paired bootstrap analysis over **1,111 test groups**.
- An Android demonstration based on MobileNetV3-Large and ONNX inference.

## Dataset overview

The raw pool contained 11,977 ROIs. Three conflicting-label samples and 181 same-label duplicates were removed, leaving 11,793 ROIs. Splits were created at group level; train, validation and test do not overlap by `group`, `parent_id` or SHA-256.

### Data sources

| Source | Clean ROIs |
|---|---:|
| Maturity | 5,668 |
| Ripeness | 2,618 |
| Thesis | 3,507 |
| **Total** | **11,793** |

### Class and split distribution

| Split | Unripe | Ripe | Damaged | Total | Groups |
|---|---:|---:|---:|---:|---:|
| Train | 3,851 | 3,786 | 595 | 8,232 | 5,181 |
| Validation | 839 | 825 | 119 | 1,783 | 1,110 |
| Test | 820 | 807 | 151 | 1,778 | 1,111 |
| **Total** | **5,510** | **5,418** | **865** | **11,793** | **7,402** |

## Research pipeline

```mermaid
flowchart TD
    A[Three public image sources] --> B[11,977 initial ROIs]
    B --> C[Conflict and duplicate removal]
    C --> D[11,793 ROIs in 7,402 groups]
    D --> E[Group-aware train validation test split]
    E --> F[Integrity Gate 20 of 20 PASS]
    F --> G[Global view, Local view, 216D descriptor]
    G --> H[Six controlled backbone experiments]
    H --> I[Grouped bootstrap and source analysis]
    I --> J[MobileNetV3-Large Android demo]
```

## Global-Local-Color architecture

Each sample is represented by:

- a **Global RGB view** at 280 × 280;
- a **Local RGB view** at 280 × 280 for the shared visual encoder;
- a 224 × 224 local crop for extracting the handcrafted descriptor;
- a **216D descriptor** consisting of 162 color features, 18 LBP features and 36 chromaticity features.

The global and local features are projected to 384 dimensions. A learned gate mixes the two views; the absolute difference between them is retained. The color branch maps 216 → 256 → 128 dimensions. Their concatenation forms an 896D vector, followed by the shared fusion classifier.

![Global-Local-Color architecture](results/figures/global_local_color_architecture.png)

![216-dimensional color-texture descriptor](results/figures/color_texture_descriptor_216d.png)

## Fair six-backbone benchmark

All six notebooks use the same final split, Global-Local-Color input, sampler, augmentation, loss, EMA, training budget and validation checkpoint rule. The backbone and its pretrained source differ. Five backbones use supervised ImageNet-1K pretraining; DINOv2 uses self-supervised LVD-142M pretraining, so this comparison is controlled but is not a pure architecture ablation.

The checkpoint criterion is:

`robust score = 0.60 × Macro-F1 + 0.40 × worst-source Balanced Accuracy`

### Test results on the same 1,778 ROIs

All quality values are percentages. FPS is forward-only, batch size 1, on a Tesla T4 and does not represent end-to-end smartphone latency.

| Backbone | Accuracy | BA | Macro-F1 | Worst-source BA | Robust score | FPS T4 |
|---|---:|---:|---:|---:|---:|---:|
| EfficientNetV2-S | 94.6569 | 95.5580 | 95.3873 | 88.8209 | 92.7608 | 54.36 |
| **DINOv2 ViT-S/14** | **96.2880** | **96.7584** | **96.9346** | 89.1913 | 93.8373 | 58.95 |
| ResNet50 | 93.5883 | 93.1778 | 93.4215 | 86.6117 | 90.6976 | 74.04 |
| MobileNetV3-Large | 93.2508 | 93.8259 | 93.8241 | 88.0932 | 91.5317 | **146.23** |
| ConvNeXt-Small | 96.1755 | 96.6732 | 96.7622 | 89.3866 | 93.8120 | 42.75 |
| **Swin-Tiny** | 96.1755 | 96.6745 | 96.5862 | **90.8478** | **94.2908** | 51.24 |

Key observations:

- DINOv2 records the highest observed Accuracy and Macro-F1, correctly classifying 1,712 of 1,778 test ROIs.
- ConvNeXt-Small and Swin-Tiny each correctly classify 1,710 ROIs, only two fewer than DINOv2.
- Swin-Tiny achieves the best worst-source BA and robust score.
- Ripeness is the most difficult source for all six configurations.
- The best global model is not necessarily the best model on the weakest source.

![Macro-F1 ranking](results/figures/macro_f1_ranking.jpg)

![Balanced Accuracy by source](results/figures/source_balanced_accuracy.jpg)

## Bootstrap and statistical interpretation

Grouped paired bootstrap uses **2,000 resamples of 1,111 test groups**, seed `20261201`, while retaining all ROIs belonging to each sampled group.

| Pair, A − B | Δ Macro-F1, percentage points | 95% CI | Interpretation |
|---|---:|---:|---|
| DINOv2 − ConvNeXt-Small | 0.1724 | [-0.58, 1.11] | Interval includes zero |
| DINOv2 − Swin-Tiny | 0.3484 | [-0.33, 1.11] | Interval includes zero |
| DINOv2 − MobileNetV3-Large | 3.1105 | [1.72, 4.66] | Positive on fixed checkpoints |
| ConvNeXt-Small − Swin-Tiny | 0.1760 | [-0.73, 1.17] | Interval includes zero |

The grouped bootstrap does **not** establish a stable Macro-F1 advantage among DINOv2, ConvNeXt-Small and Swin-Tiny. This does not prove equivalence. Wilson intervals for Accuracy and ROI-level McNemar results are retained as descriptive or supplementary evidence because ROI independence is not guaranteed. The analysis concerns fixed checkpoints and does not replace multi-seed training.

![Grouped bootstrap confidence intervals](results/figures/bootstrap_confidence_intervals.png)

## Why MobileNetV3-Large for the Android prototype?

| Criterion | MobileNetV3-Large | DINOv2 ViT-S/14 | Trade-off |
|---|---:|---:|---|
| Parameters | 4.29 M | 22.78 M | 5.31× fewer |
| Checkpoint | 16.58 MiB | 86.98 MiB | 5.25× smaller |
| FPS on T4 | 146.23 | 58.95 | 2.48× faster |
| Macro-F1 | 93.8241% | 96.9346% | −3.1105 points |
| Incorrect test ROIs | 120 | 66 | +54 errors |
| ECE | 2.5363% | 2.6924% | Lower observed ECE |

MobileNetV3-Large is selected as an **initial deployment candidate**, not as the best classifier. It is the only tested configuration simultaneously below 5 million parameters and 20 MiB. The T4 speed measurement excludes preprocessing and must not be interpreted as smartphone latency.

![Quality, speed and parameter trade-off](results/figures/deployment_tradeoff.jpg)

## Android application

The Android prototype uses the MobileNetV3-Large ONNX package and supports:

- image capture and three-class probability display;
- offline inference and a clear advisory message;
- field records including sample or tree ID, garden or lot, cultivar, observed status and notes;
- separate storage of the AI prediction and user observation;
- history search, filtering and data export;
- optional Supabase synchronization.

The main flow was functionally tested on a Redmi Note 13 running Android 13. This is a demonstration, not yet an independent field validation or a full mobile latency, RAM, battery and thermal benchmark.

<p align="center">
  <img src="results/figures/android_analysis_screen.jpg" alt="Android analysis screen" width="310" />
  <img src="results/figures/android_field_history_screens.jpg" alt="Android field form and history" width="430" />
</p>

Download the installable package: **[DurianHarvestMobile-standalone.apk](application/DurianHarvestMobile-standalone.apk)**.

## Limitations

- Labels are inherited from public sources and are not yet paired with Brix, firmness, fruit age or expert assessment on the same fruit.
- The benchmark contains fruit ROIs rather than an independent smartphone field-test set.
- Each backbone was trained with one seed; different pretrained sources remain a confounding factor.
- The contribution of each Global, Local and Color branch requires trained ablation experiments.
- The current demo has no end-to-end detector and no complete target-device performance benchmark.

## Future work

1. Collect an independent smartphone dataset indexed by fruit, tree, garden, device and time, with expert or agricultural measurements.
2. Add durian detection and evaluate the complete image-to-decision pipeline.
3. Repeat training with multiple seeds and leave-one-source-out evaluation.
4. Train Global-only, Local-only, Color-only and fused ablations.
5. Evaluate calibration, selective prediction and an abstention policy for uncertain images.
6. Measure P50/P95 latency, RAM, temperature and battery use; then evaluate FP16, INT8 and TFLite deployment.

## Repository structure

```text
durian-harvest-ai/
├── README.md
├── CITATION.cff
├── .gitattributes
├── .gitignore
├── application/
│   └── DurianHarvestMobile-standalone.apk
├── docs/
│   ├── Thesis_Report_...docx
│   ├── Thesis_Report_...pdf
│   ├── Defense_Slides.pdf
│   ├── Code_Data_Crosscheck.pdf
│   └── Team_Work_Assignment.docx
├── notebooks/
│   ├── data.ipynb
│   └── six model notebooks
└── results/
    ├── figures/
    └── tables/
```

## Project status

This repository is a compact academic review package. It intentionally excludes datasets, manifests, model checkpoints, raw experiment outputs, API credentials and application source code. The included APK is tracked by the supplied Git LFS configuration. No AAB file was present in the official files supplied for this package.

## Authors and supervision

| Role | Name |
|---|---|
| Student | Nguyễn Thị Mỹ Duyên |
| Student | Nguyễn Thị Thúy Kiều |
| Supervisor | TS. Lê Trọng Ngọc |
| Institution | Industrial University of Ho Chi Minh City, IUH |
| Program | Data Science, 2026 |

## Academic notice

This repository is provided for thesis review and academic assessment. Dataset licenses and third-party model licenses remain with their respective owners. Please cite the thesis when reusing its analysis or figures.
