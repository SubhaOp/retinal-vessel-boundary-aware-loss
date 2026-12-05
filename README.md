# Retinal Vessel Segmentation with Boundary-Aware Losses

### Deep Learning-Based Retinal Blood Vessel Segmentation Using the DRIVE Dataset

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python" />
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-red?logo=pytorch" />
  <img src="https://img.shields.io/badge/Dataset-DRIVE-green" />
  <img src="https://img.shields.io/badge/Task-Image%20Segmentation-purple" />
  <img src="https://img.shields.io/badge/Status-Completed-success" />
</p>

---

## 1. Project Overview

Retinal vessel segmentation is an important task in medical image analysis that involves identifying and extracting blood vessels from retinal fundus images.

This project investigates automated retinal blood vessel segmentation using deep learning, with a particular focus on the effect of different loss functions on segmentation performance.

The **DRIVE (Digital Retinal Images for Vessel Extraction)** dataset is used to train and evaluate a ResNet34-based U-Net architecture.

Four loss-function configurations are experimentally compared:

1. Binary Cross-Entropy (BCE)
2. Dice Loss
3. BCE + Dice Loss
4. Boundary-Aware Loss

The primary objective is to investigate whether incorporating boundary-related information into the training objective can improve the segmentation of retinal vessels, particularly thin vessels and vessel boundaries.

The project includes dataset preprocessing, model implementation, training, checkpoint selection, quantitative evaluation, qualitative visualization and pixel-level error analysis.

## 2. Project Objectives

- Implement a deep learning-based retinal vessel segmentation model.
- Use the DRIVE dataset for model training and evaluation.
- Develop a ResNet34 U-Net architecture.
- Compare four different loss-function configurations.
- Investigate the effect of boundary-aware loss on thin-vessel segmentation.
- Evaluate performance using standard and specialized segmentation metrics.
- Analyze segmentation errors through TP, FP, FN and TN.

## 3. Project Architecture

The project follows an encoder-decoder segmentation pipeline.

```text
             Retinal Fundus Image
                      |
                      v
             Image Preprocessing
                      |
                      v
                 ResNet34
                  Encoder
                      |
                      v
             Multi-scale Features
                      |
                      v
                U-Net Decoder
                      |
                      v
              Segmentation Logits
                      |
                      v
               Sigmoid Activation
                      |
                      v
                Binary Threshold
                      |
                      v
             Retinal Vessel Mask
```

### ResNet34 U-Net

The architecture combines a pretrained ResNet34 encoder with a U-Net-style decoder.

**Encoder**
- ResNet34 backbone
- ImageNet-pretrained weights
- Hierarchical feature extraction

**Decoder**
- Bilinear upsampling
- Skip connections
- Multi-scale feature fusion
- Single-channel segmentation output

| Property | Configuration |
|---|---|
| Architecture | ResNet34 U-Net |
| Framework | PyTorch |
| Input | RGB fundus image |
| Output | Single-channel logits |
| Parameters | Approximately 24.51 million |
| Inference activation | Sigmoid |
| Binary threshold | 0.5 |

## 4. Dataset Description

This project uses the DRIVE retinal fundus image dataset.

| Dataset component | Number |
|---|---:|
| Training images | 20 |
| Test images | 20 |
| Images used for training | 16 |
| Validation images | 4 |
| Validation image IDs | 23, 35, 39, 36 |

The labelled training set was divided into 16 training images and 4 validation images.

The official test images were used to generate predictions. Quantitative test-set metrics were not calculated.

### 4.1 Preprocessing

The preprocessing pipeline includes:

- Loading retinal images in RGB format.
- Scaling image values to the range [0, 1].
- Binarization of vessel annotations and field-of-view masks using a threshold greater than 127.
- Reflection padding for input images.
- Zero padding for vessel masks and FOV masks.
- Padding dimensions to be divisible by 32.
- Cropping predictions back to original image dimensions for evaluation.

**Original image dimensions:** 584 × 565 pixels

**Common padded dimensions:** 608 × 576 pixels

Synchronized image and mask augmentation includes flips and 0°/180° rotations.

## 5. Experimental Design

Four experiments were conducted using the same ResNet34 U-Net architecture.

| Experiment | Loss function | Configuration |
|---|---|---|
| E1 | BCE | Binary Cross-Entropy |
| E2 | Dice | Dice Loss |
| E3 | BCE + Dice | 0.5 BCE + 0.5 Dice |
| E4 | Boundary-Aware | 0.4 BCE + 0.4 Dice + 0.2 Boundary-Weighted BCE |

### 5.1 Boundary-Aware Loss

The boundary-aware configuration combines region-based segmentation objectives with a boundary-weighted component.

The boundary component approximates boundary regions using 3 × 3 dilation and erosion operations and assigns a boundary weight of 3.0.

The combined objective is:

\[
L = 0.4L_{BCE} + 0.4L_{Dice} + 0.2L_{Boundary}
\]

This experiment investigates whether emphasizing boundary regions improves the segmentation of fine retinal structures.

## 6. Evaluation Metrics

The models were evaluated using standard segmentation metrics and additional boundary- and topology-oriented metrics.

| Metric | Purpose |
|---|---|
| Dice | Measures overlap between predicted and ground-truth vessels |
| IoU | Measures intersection over union |
| Precision | Measures correctness of predicted vessel pixels |
| Recall | Measures the proportion of ground-truth vessels detected |
| Accuracy | Measures overall pixel classification correctness |
| Boundary F1 | Measures boundary agreement |
| clDice | Evaluates topology-oriented vessel connectivity |
| Thin-Vessel Dice | Evaluates a ground-truth-derived thin-vessel region |

All validation metrics were evaluated on original image dimensions and restricted to the field-of-view region.

## 7. Experimental Results

The following tables present the final verified validation results.

Standard metrics are reported as mean ± sample standard deviation across four validation images. Specialized metrics are reported as audited single values.

### 7.1 Standard Metrics

| Model | Dice | IoU | Precision | Recall |
|---|---:|---:|---:|---:|
| E1 – BCE | 0.8085 | 0.6787 | 0.8397 | 0.7815 |
| E2 – Dice | 0.8088 | 0.6793 | 0.8226 | 0.7989 |
| E3 – BCE + Dice | 0.8133 | 0.6858 | 0.8278 | **0.8031** |
| E4 – Boundary-Aware | **0.8135** | **0.6859** | **0.8660** | 0.7696 |

### 7.2 Additional Metrics

| Model | Accuracy | Boundary F1 | clDice | Thin-Vessel Dice |
|---|---:|---:|---:|---:|
| E1 – BCE | 0.9537 | 0.8877 | 0.8229 | 0.6381 |
| E2 – Dice | 0.9531 | 0.8989 | 0.8349 | 0.6546 |
| E3 – BCE + Dice | 0.9543 | 0.9077 | **0.8388** | 0.6560 |
| E4 – Boundary-Aware | **0.9561** | **0.9136** | 0.8367 | **0.6641** |

### 7.3 Key Observations

- E4 achieved the highest reported mean Dice, IoU, Precision and Accuracy.
- E4 also achieved the highest Boundary F1 and Thin-Vessel Dice.
- E3 achieved the highest Recall and clDice.
- The differences between the models are relatively small.
- Results should be interpreted cautiously because the validation set contains only four images.

The E2 experiment used a different initial learning rate from the other experiments, so the comparison is not a perfectly controlled loss-only comparison.

## 8. Visual Results

### 8.1 Qualitative Comparison

Comparison of the ground-truth vessel annotation with predictions from all four experimental models.

![Qualitative Comparison](results/figures/figure_5_qualitative_comparison_image23.png)

### 8.2 Pixel-Level Error Analysis

Visualization of True Positives (TP), False Positives (FP), False Negatives (FN) and True Negatives (TN).

![Error Analysis](results/figures/figure_6_error_analysis_image23.png)

### 8.3 Training and Validation Loss

Training and validation loss curves for the four experiments.

![Loss Curves](results/figures/audited_loss_curves.png)

### 8.4 Dice and IoU Comparison

![Dice and IoU](results/figures/figure_1_dice_iou_comparison.png)

### 8.5 Precision and Recall Comparison

![Precision and Recall](results/figures/figure_2_precision_recall_comparison.png)

### 8.6 Specialized Metrics Comparison

Comparison of Boundary F1, clDice and Thin-Vessel Dice.

![Specialized Metrics](results/figures/figure_3_specialized_metrics_comparison.png)

### 8.7 Overall Performance Comparison

![Overall Metrics](results/figures/figure_7_all_metrics_comparison.png)

## 9. Pixel-Level Error Analysis

The project also investigates the pixel-level errors produced by the four models.

| Term | Meaning |
|---|---|
| TP | Vessel pixels correctly predicted as vessels |
| FP | Background pixels incorrectly predicted as vessels |
| FN | Vessel pixels incorrectly predicted as background |
| TN | Background pixels correctly predicted as background |

Aggregate counts across the four validation images:

| Model | TP | FP | FN | TN |
|---|---:|---:|---:|---:|
| E1 – BCE | 89,323 | 16,872 | 25,235 | 779,080 |
| E2 – Dice | 91,204 | 19,311 | 23,354 | 776,641 |
| E3 – BCE + Dice | 92,041 | 19,066 | 22,517 | 776,886 |
| E4 – Boundary-Aware | 87,939 | **13,382** | 26,619 | 782,570 |

These counts are pooled across the four validation images, cropped to original dimensions and restricted to the FOV.

## 10. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Deep learning framework |
| NumPy | Numerical computation |
| OpenCV | Image processing |
| Matplotlib | Visualization |
| Google Colab | GPU-based training |
| Google Drive | Dataset and checkpoint storage |
| Git and GitHub | Version control and project management |

## 11. Repository Structure

```text
retinal-vessel-boundary-aware-loss/
│
├── README.md
│
├── src/
│   ├── dataset.py
│   ├── losses.py
│   ├── preprocessing.py
│   └── models/
│       ├── resnet_unet.py
│       └── unet.py
│
├── scripts/
│   └── verify_dataset.py
│
└── results/
    └── figures/
        ├── audited_loss_curves.png
        ├── figure_1_dice_iou_comparison.png
        ├── figure_2_precision_recall_comparison.png
        ├── figure_3_specialized_metrics_comparison.png
        ├── figure_5_qualitative_comparison_image23.png
        ├── figure_6_error_analysis_image23.png
        └── figure_7_all_metrics_comparison.png
```

Training and experimental result artifacts were maintained in the Google Colab and Google Drive workflow.

## 12. Limitations

1. Only four images were used for validation.
2. Four loss configurations were evaluated using one model architecture.
3. The initial learning rate differed for the Dice-only experiment.
4. Specialized metrics use project-specific implementations.
5. Detailed error analysis focused primarily on validation image 23.
6. Quantitative evaluation on the official test set was not performed.
7. Cross-dataset generalization was not evaluated.

## 13. Future Work

- Evaluate on a larger validation set.
- Repeat experiments with multiple random seeds.
- Compare other segmentation architectures such as U-Net++, Attention U-Net and transformer-based models.
- Investigate improved boundary and topology-aware loss functions.
- Perform quantitative test-set evaluation using appropriate ground-truth annotations.
- Evaluate generalization on STARE and CHASE_DB1 datasets.
- Develop an interactive research prototype for retinal vessel visualization.

## 14. Project Information

**Project Title:** Retinal Vessel Segmentation with Boundary-Aware Losses Using the DRIVE Dataset

**Internship:** IDEAS TIH Autumn Internship 2026

**Institute:** Indian Statistical Institute, Kolkata

**Supervisor:** Anabik Pal

**Project Type:** Individual Research / Machine Learning Project

**GitHub Repository:** [Retinal Vessel Segmentation](https://github.com/SubhaOp/retinal-vessel-boundary-aware-loss)

## 15. References

1. J. Staal et al., “Ridge-based vessel segmentation in color images of the retina,” *IEEE Transactions on Medical Imaging*, 2004.
2. O. Ronneberger, P. Fischer and T. Brox, “U-Net: Convolutional Networks for Biomedical Image Segmentation,” MICCAI, 2015.
3. K. He et al., “Deep Residual Learning for Image Recognition,” CVPR, 2016.
4. S. Shit et al., “clDice—a Novel Topology-Preserving Loss Function for Tubular Structure Segmentation,” CVPR, 2021.

---

**Author:** SubhaOp

*This project is an academic research implementation and is not a clinically validated diagnostic system.*
