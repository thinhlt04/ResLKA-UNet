# ResLKA-UNet: Two-Stage U-Net with Large Kernel Attention for Liver Tumor Segmentation

## Overview

This repository presents the official implementation of:

**“A Coarse-to-Fine and Context-Aware Framework with Large Kernel Attention for Liver Tumor Segmentation in CT”**

We propose a **coarse-to-fine two-stage segmentation framework** for automatic liver and liver tumor segmentation from CT scans.

The pipeline consists of:

- **Stage 1 – Liver Segmentation**
  - ResNet50-based U-Net, encoder initialized from ImageNet-pretrained weights
  - Batch Normalization (BN) retained as in the original ResNet-50 to preserve the pretrained feature statistics
  - Whole-slice liver localization

- **Stage 2 – Tumor Segmentation**
  - ROI masking based on the liver mask (non-liver pixels are suppressed)
  - ResNet50 encoder with BN replaced by Group Normalization (GN) for stability with small effective batch sizes
  - Large Kernel Attention (LKA) for long-range spatial context
  - Fine-grained tumor segmentation inside the liver region

Both stages take a single-channel CT slice replicated to 3 channels to match the pretrained encoder.

Performance on LiTS17:
- **98.49% Dice** (Liver)
- **84.18% Dice** (Tumor)

---

## Motivation

Liver tumor segmentation is challenging due to:

- Severe class imbalance
- Small tumor size
- Low contrast boundaries
- High anatomical variability

To address these issues, we introduce:

- A **two-stage ROI-based framework**
- **Large Kernel Attention (LKA)** for global spatial modeling
- A **hybrid loss** (Dice + BCE for liver, Dice + BCE + Focal for tumor)

---

## Model Architecture

### 1. Two-Stage Framework

Stage 1:
- Input: Full CT slice
- Output: Liver mask

Stage 2:
- Input: ROI image `X_ROI = X ⊙ M`, i.e. the CT slice masked by the liver mask `M` (non-liver pixels suppressed)
- Output: Tumor mask

`M` comes from the ground-truth annotation during training and from the Stage 1 prediction during inference.
This reduces background interference and improves tumor sensitivity.

---

### 2. Encoder Backbone

- ResNet-50, initialized from ImageNet-pretrained weights
- Residual connections improve training stability
- Normalization differs per stage:
  - **Stage 1:** BatchNorm (BN) layers are kept as in the original ResNet-50 to fully leverage the pretrained weights
  - **Stage 2:** every BN layer in the encoder is replaced with **Group Normalization (GN, 16 groups)**. Convolutional weights stay pretrained; GN parameters are newly initialized. GN does not depend on batch statistics, so it is more robust to the small effective batch size of region-focused inputs
- Decoder blocks (transposed convolution, skip concatenation, two 3×3 convolutions with ReLU) contain no normalization layers

---

### 3. Large Kernel Attention (LKA)

- Decomposes a large-kernel convolution into depthwise, depthwise dilated and 1×1 pointwise convolutions; the result acts as a spatial attention map
- Expands receptive field efficiently
- Captures long-range spatial dependencies
- Lightweight alternative to full Transformer attention

---

### 4. Loss Function

- Stage 1 (liver): `L_liver = 0.5 · Dice + 0.5 · BCE`
- Stage 2 (tumor): `L_tumor = 0.5 · Dice + 0.5 · BCE + 0.5 · Focal` (focal γ = 2)
---

## Dataset

### LiTS17 (Liver Tumor Segmentation Challenge)

- 131 contrast-enhanced abdominal CT volumes
- Manual liver and tumor annotations
- 7,190 tumor-containing slices extracted
- Train/Val/Test split: 6:2:2

You can using our preprocessed dataset: **[Preprecessed dataset](https://www.kaggle.com/datasets/thnhlngtrng/lits17)** 

---

## Results

| Task | Dice Score | IoU |
|------|------------|-----|
| Liver Segmentation | **98.49%** |**97.08%**|
| Tumor Segmentation | **84.18%** |**77.11%**|

The proposed method improves tumor boundary delineation and small lesion detection compared to baseline U-Net variants.

___
## Pretrained Weight

You can download our weights: **[Models Weight](https://drive.google.com/drive/folders/1wMYRC2TOLUSjnYCqrmxQ_juzThzk6Bn3?usp=sharing)**
