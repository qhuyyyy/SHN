# Sequential Hierarchical Learning for Endoscopic Classification

## Overview

Deep learning-based computer-aided diagnosis (CAD) systems have shown promising results in automating lesion detection and classification in endoscopic images. However, most existing approaches treat lesion classification as a _flat_ multi-class problem, where all classes are considered independent and equally important. This paradigm can produce **clinically implausible predictions** that violate fundamental anatomical and pathological constraints (e.g., predicting a Z-line landmark for a colonoscopy image, or classifying a normal structure as cancer).

Our approach models the **hierarchical structure of clinical reasoning**: physicians first identify the anatomical location (Upper GI, Colon, Recto-anal), then assess the disease group (Normal, Benign, Pre-cancer, Cancer), and finally determine the specific lesion type. We propose a **Sequential Hierarchical Network** that predicts these levels in a cascaded manner, ensuring anatomical and pathological consistency.

### Key Features

- **Sequential Hierarchical Architecture**: Predictions cascade following clinical reasoning (Anatomy → Disease Group → Fine-grained)
- **Hierarchical Consistency Loss**: Enforces consistency between hierarchy levels
- **Clinical Severity-Aware Loss**: Penalizes severe misclassifications (wrong organ, wrong disease group)
- **Zero Hierarchy Violations**: Achieves 0.0% HVR on test sets while maintaining high accuracy
- **Cross-Dataset Generalization**: Robust performance on HyperKvasir and Kvasir_v2 datasets

## Architecture

### Sequential Hierarchical Network

Our primary model follows a sequential clinical reasoning path:

1. **Anatomy Head**: Predicts anatomical location (3 classes) directly from backbone features
2. **Disease Group Head**: Predicts disease category (4 classes) conditioned on anatomy prediction via attention mechanism
3. **Fine-grained Head**: Predicts specific lesion type (14 classes) conditioned on both anatomy and disease embeddings

The network uses an ImageNet pre-trained backbone (EfficientNet-B0 or ResNet-50) to extract feature representations, and employs embedding layers to encode predictions from upstream heads for conditioning downstream predictions.

**Key Components:**

- **Feature-Anatomy Attention**: MLP-based attention mechanism to combine backbone features and anatomy embeddings
- **Auxiliary Disease Head**: Provides additional supervision by predicting disease directly from features (training only)
- **Teacher Forcing**: Uses ground-truth labels during training, model predictions during inference

For comparison, we also provide a **Multi-task Learning with Constraints** variant, where the same three heads operate in parallel on shared features and are trained with the same consistency and severity-aware objectives.

## Results

### In-Domain Performance (CRCCD Test Set)

| Model                                  | Fine Acc   | Anatomy Acc | Disease Acc | HVR       | Severity |
| -------------------------------------- | ---------- | ----------- | ----------- | --------- | -------- |
| **Sequential (ResNet-50)**             | **96.74%** | **99.77%**  | **96.86%**  | **0.00%** | **0.71** |
| **Sequential (EfficientNet-B0)**       | **96.51%** | **99.54%**  | **96.63%**  | **0.00%** | **0.59** |
| MTL with Constraints (EfficientNet-B0) | 96.29%     | 99.60%      | 96.46%      | 0.51%     | 2.14     |
| Flat (EfficientNet-B1)                 | 96.17%     | ---         | ---         | ---       | ---      |

### Cross-Dataset Generalization

| Dataset         | Model                        | Fine Acc   | Anatomy Acc | Disease Acc | HVR       | Severity |
| --------------- | ---------------------------- | ---------- | ----------- | ----------- | --------- | -------- |
| **HyperKvasir** | Sequential (EfficientNet-B0) | **95.40%** | **99.83%**  | **95.46%**  | **0.00%** | **1.34** |
| **Kvasir_v2**   | Sequential (EfficientNet-B0) | **93.14%** | **99.83%**  | **93.19%**  | **0.00%** | **1.20** |

**Key Findings:**

- Sequential hierarchical models achieve **zero hierarchy violations (0.0% HVR)** on all test sets
- Significantly lower clinical error severity scores compared to flat and multi-task baselines
- Maintains high accuracy while eliminating clinically implausible predictions

## Installation

### Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA-capable GPU (recommended)

### Setup

1. Clone the repository:

2. Create a virtual environment:

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Repository Structure

```text
IAST PR2 - Copy/
├── dataset_CRCCD/
├── dataset_hyper_kvasir/
│   ├── image-labels.csv
│   └── license.txt
├── dataset_kvasir_v2/
├── data_crccd.py
├── data_hyper_kvasir.py
├── data_kvasir_v2.py
├── eval.py
├── hierarchy.py
├── losses.py
├── metrics_hierarchical.py
├── model_sequential_hierarchical.py
├── README.MD
├── requirements.txt
└── train_sequential_hierarchical.py
```

## Dataset Preparation

### CRCCD Dataset (Training)

The Colorectal Cancer Classification Dataset (CRCCD) is used for training all models. It contains 14 fine-grained lesion classes organized hierarchically:

- **3 Anatomical Regions**: Upper GI, Colon, Recto-anal
- **4 Disease Groups**: Normal, Benign, Pre-cancer, Cancer
- **14 Fine-grained Classes**: ASCENDINGCOLON_ADENOCARCINOMA, COLONADENOCARCINOMA, POLYPS, etc.

**Dataset Structure:**

```
dataset_CRCCD/
├── train/
│   ├── ASCENDINGCOLON_ADENOCARCINOMA/
│   ├── COLONADENOCARCINOMA/
│   └── ...
└── test/
    ├── ASCENDINGCOLON_ADENOCARCINOMA/
    ├── COLONADENOCARCINOMA/
    └── ...
```

**Statistics:**

- Training: 7,000 images (500 per class)
- Test: 1,750 images (125 per class)
- Total: 8,750 images

### Cross-Dataset Evaluation

- **HyperKvasir**: 5,821 images mapped to 5 CRCCD classes
- **Kvasir_v2**: 7,000 images mapped to 6 CRCCD classes

Both datasets are used exclusively for evaluation (no training).

## Usage

### Training

#### Sequential Hierarchical Network (Our Proposed Method)

**Train with EfficientNet-B0:**

```bash
python train_sequential_hierarchical.py \
    --data-root "dataset_CRCCD" \
    --epochs 30 \
    --batch-size 16 \
    --lr 1e-4 \
    --backbone efficientnet_b0 \
    --embedding-dim 64 \
    --dropout 0.2 \
    --weight-disease 1.5 \
    --label-smoothing 0.1 \
    --use-focal-loss-disease \
    --log-json "logs_sequential_efficientnet_b0.json"
```

**Train with ResNet-50:**

```bash
python train_sequential_hierarchical.py \
    --data-root "dataset_CRCCD" \
    --epochs 30 \
    --batch-size 16 \
    --lr 1e-4 \
    --backbone resnet50 \
    --embedding-dim 64 \
    --dropout 0.2 \
    --log-json "logs_sequential_resnet50.json"
```

### Evaluation

#### Evaluate Sequential Hierarchical Model

**Evaluate on all datasets (CRCCD, HyperKvasir, Kvasir_v2):**

```bash
python eval.py \
    --mode sequential \
    --backbone efficientnet_b0 \
    --checkpoint checkpoints_sequential/best_sequential_efficientnet_b0.pth \
    --data-root-crccd "dataset_CRCCD" \
    --data-root-hyper "dataset_hyper_kvasir" \
    --data-root-kvasir2 "dataset_kvasir_v2" \
    --embedding-dim 64 \
    --output-dir "evaluation_results"
```

**Evaluate with ResNet-50:**

```bash
python eval.py \
    --mode sequential \
    --backbone resnet50 \
    --checkpoint checkpoints_sequential/best_sequential_resnet50.pth \
    --data-root-crccd "dataset_CRCCD" \
    --data-root-hyper "dataset_hyper_kvasir" \
    --data-root-kvasir2 "dataset_kvasir_v2" \
    --embedding-dim 64 \
    --output-dir "evaluation_results"
```
