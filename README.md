# Analysing Tooth Size Discrepancy with E-Space Using AI 🦷

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-AttentionResUNet-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Real--Time_AI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Contour_Analysis-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Docker & Railway](https://img.shields.io/badge/Cloud_Deploy-Railway_Docker-0B0D0E?logo=railway&logoColor=white)](https://railway.app/)
[![ROC-AUC](https://img.shields.io/badge/ROC--AUC-99.86%25-10B981)](#74-classification-metrics-confusion-matrices--roc-auc)

A **Real-Time Healthcare AI Web Application** for evaluating **E-Space (Leeway Space of Nance)** and **Tooth Size Discrepancy** on mixed-dentition dental panoramic radiographs (OPGs).

The system implements a **Two-Stage Coarse-to-Fine Multi-Task Attention Residual U-Net (`AttentionResUNet` + `ASPP` + Spatial-Attention Width Regression + 2× Test-Time Augmentation)** to segment the mandibular **2nd Primary Molars (Teeth 85 & 75)** and underlying **Permanent 2nd Premolars (Teeth 45 & 35)** on **any unseen raw panoramic radiograph** (`.jpg`, `.png`, `.tif`), extracts mesial and distal contour contact points (`cv2.findContours`), calibrates pixel widths to real-world millimeters (`px/mm`), and provides an **interactive HTML5 Canvas contact-point editor** that dynamically recalculates widths and E-Space in real time (`< 5 ms`).

---

## Table of Contents

1. [Clinical Background & Problem Statement](#1-clinical-background--problem-statement)
2. [Step-by-Step 5-Stage Methodology](#2-step-by-step-5-stage-methodology)
3. [System Architecture & Visual Flow Diagrams](#3-system-architecture--visual-flow-diagrams)
   - [3.1 High-Level System Architecture Diagram](#31-high-level-system-architecture-diagram)
   - [3.2 Level-0 Context & Level-1 Detailed Data Flow Diagrams (DFD)](#32-level-0-context--level-1-detailed-data-flow-diagrams-dfd)
   - [3.3 Two-Stage Multi-Task AttentionResUNet + ASPP Architecture Diagram](#33-two-stage-multi-task-attentionresunet--aspp-architecture-diagram)
   - [3.4 Real-Time Interactive Contact-Point Orchestration Sequence Diagram](#34-real-time-interactive-contact-point-orchestration-sequence-diagram)
   - [3.5 Data Model & Entity-Relationship Diagram (ERD)](#35-data-model--entity-relationship-diagram-erd)
4. [Visual Verification on Brand-New Unseen Multi-Scanner OPGs](#4-visual-verification-on-brand-new-unseen-multi-scanner-opgs)
5. [Repository Structure](#5-repository-structure)
6. [Installation, Training & Cloud Deployment Guide](#6-installation-training--cloud-deployment-guide)
7. [Complete Statistical Analysis & Evaluation Results](#7-complete-statistical-analysis--evaluation-results)
   - [7.1 Honest End-to-End Unseen Held-Out Test Evaluation (Two-Stage Multi-Task AttentionResUNet)](#71-honest-end-to-end-unseen-held-out-test-evaluation-two-stage-multi-task-attentionresunet)
   - [7.2 Regression Error Metrics (MAE, MSE, RMSE, ICC, Bland-Altman LoA)](#72-regression-error-metrics-mae-mse-rmse-icc-bland-altman-loa)
   - [7.3 Segmentation Accuracy Metrics (Dice Coefficient, IoU, Pixel Accuracy)](#73-segmentation-accuracy-metrics-dice-coefficient-iou-pixel-accuracy)
   - [7.4 Classification Metrics, Confusion Matrices & ROC-AUC](#74-classification-metrics-confusion-matrices--roc-auc)
   - [7.5 Stage 3 Augmentation Robustness Across 600 Augmented Radiographs](#75-stage-3-augmentation-robustness-across-600-augmented-radiographs)
   - [7.6 Clinical Dataset Descriptive & Paired Inferential Statistics (N = 293)](#76-clinical-dataset-descriptive--paired-inferential-statistics-n--293)
8. [API Reference](#8-api-reference)

---

## 1. Clinical Background & Problem Statement

In pediatric dentistry and interceptive orthodontics, **E-Space** (the width difference between the primary second molar and its permanent second premolar successor) determines whether sufficient space exists for the permanent first molar to undergo a favorable late mesial shift into Class I occlusion:

$$\text{E-Space}_{\text{mm}} = \text{MDW}_{\text{2nd Primary Molar (mm)}} - \text{MDW}_{\text{2nd Premolar (mm)}}$$

- **Target Anatomical Teeth (FDI Notation)**:
  - **Right Mandibular Quadrant**: Primary Second Molar (**Tooth 85**) and Permanent Second Premolar (**Tooth 45**).
  - **Left Mandibular Quadrant**: Primary Second Molar (**Tooth 75**) and Permanent Second Premolar (**Tooth 35**).
- **Clinical Risk Stratification**:
  - **Adequate / Favorable E-Space ($\ge 1.50\text{ mm}$)**: Sufficient leeway space for late mesial shift.
  - **Borderline / Reduced E-Space ($0.00\text{ to }1.49\text{ mm}$)**: Space supervision and passive space maintainer (e.g., lingual holding arch) advised.
  - **Negative E-Space / Discrepancy ($< 0.00\text{ mm}$)**: Permanent premolar exceeds primary molar width; high crowding/impaction risk.

---

## 2. Step-by-Step 5-Stage Methodology

| Stage | Methodology Stage | Implementation Details | Source Module |
| :---: | :--- | :--- | :--- |
| **Stage 1** | **Data Collection & Preprocessing** | Links `315` multi-scanner panoramic radiographs (`NewTom` 1844×1044, `2D_Image_Shot` 1662×952 with ruler, and `Light box` 2048×1127 `.tif` with white borders) to `293` clinical ground-truth records (`mesiodistal_width.docx`). Applies active-frame border detection, robust percentile normalization, bilateral denoising (`d=5, σ=35`), and `CLAHE` (`clipLimit=2.2, 8×8`). Stratified **70% Train / 15% Val / 15% Test** split across `.jpg`, `.png`, and `.tif` prior to model fitting. | `prepare_dataset.py` |
| **Stage 2** | **Data Annotation & Binary/Multi-Class Masks** | Annotates Teeth `85`, `45`, `75`, and `35` into **Binary Masks** (Teeth = `255` white, Background = `0` black) and 5-class masks (`0..4`) aligned with anatomical occlusal gaps and root furcation crypts. | `prepare_dataset.py` |
| **Stage 3** | **Two-Stage Multi-Task AttentionResUNet Training** | **Stage 3A (`coarse_attention_resunet.pt`)**: Pure-visual 4-level Residual Attention U-Net + ASPP (`128×256`, no CoordConv shortcut) trained with horizontal flip (`L ↔ R` class swap), `±9%` shift, `0.86–1.14×` scale, `±7°` rotation, photometric jitter, and synthetic scanner borders. **Stage 3B (`roi_multitask_attention_resunet.pt`)**: 2.3× zoomed mandibular ROI network (`192×384`) jointly trained with Unweighted CE + Precision-Weighted Tversky Loss (`α=0.62`), Spatial-Attention Centroid Loss, and Direct Mesiodistal Width & E-Space Smooth-L1 Loss. | `model_arch.py` & `train_unet.py` |
| **Stage 4** | **Tooth Segmentation & Contour Width Measurement** | Runs `2×` Test-Time Augmentation (Original + H-Flip), bilinearly maps smooth probability maps back into exact original `(H, W)` raw X-ray coordinates, applies smooth elliptical interdental separation so masks never bleed into the 1st permanent molar, extracts `cv2.findContours`, and computes leftmost ($x_{\min}$) and rightmost ($x_{\max}$) mesial/distal contact points ($\text{MDW}_{\text{px}} = |x_{\text{right}} - x_{\text{left}}|$). | `inference.py` |
| **Stage 5** | **Real-World Unit Conversion & Interactive Adjustment** | Detects scale marker / DPI ratio (`px_per_mm`) to convert pixel widths into millimeters ($\text{MDW}_{\text{mm}} = \text{MDW}_{\text{px}} / \text{px\_per\_mm}$) and computes bilateral E-Space. Clinicians can drag any of the **8 contact handles (`L` / `R`)** directly on the HTML5 Canvas to recalculate widths and E-Space in `< 5 ms`. | `app.py` & `static/index.html` |

![Methodology Pipeline Results](results/figures/methodology_pipeline_results.png)

---

## 3. System Architecture & Visual Flow Diagrams

### 3.1 High-Level System Architecture Diagram

![System Architecture and Real-Time AI Orchestration Pipeline](results/figures/system_architecture_orchestration.png)

```mermaid
flowchart TB
    subgraph DataLayer["1. Data Ingestion & Multi-Scanner Preprocessing (prepare_dataset.py)"]
        RAW["Raw Panoramic Radiographs\n(NewTom JPG/PNG | 2D_Image_Shot Ruler | Light-box TIFF)"]
        DOCX["Clinical Ground Truth\nmesiodistal_width.docx (293 Patients)"]
        FRAME["Active Frame Border Detector\n+ Percentile Norm + Bilateral Denoise + CLAHE"]
        SPLIT["Stratified 70/15/15 Split\nTrain (121) | Val (25) | Test (29)"]
        RAW --> FRAME --> SPLIT
        DOCX --> SPLIT
    end

    subgraph Stage3A["2. Stage 3A: Pure-Visual Coarse Localization (128x256)"]
        COARSE["AttentionResUNet + ASPP (1-ch Grayscale)\n2x Test-Time Augmentation (Original + H-Flip)"]
        COM["Bloat-Free Center-of-Mass Tooth Centroids\nDynamic 2:1 Mandibular ROI Crop (rx0, ry0, rx1, ry1)"]
        COARSE --> COM
    end

    subgraph Stage3B["3. Stage 3B: High-Res Multi-Task ROI Refinement (192x384, 2.3x Zoom)"]
        ROI["MultiTaskAttentionResUNet + ASPP (3-ch ROI + Rel Coords)\n2x Test-Time Augmentation"]
        SEG["Crisp 5-Class Probabilities\n(Unweighted CE + Tversky α=0.62)"]
        REG["Spatial-Attention Centroid (cx, cy)\n& Direct Mesiodistal Width Head (w_px)"]
        ROI --> SEG
        ROI --> REG
    end

    subgraph AppLayer["4. Stage 4 & 5: Pixel-Accurate Mapping & Real-Time FastAPI App (app.py)"]
        MAP["Bilinear Upsampling into Exact (H, W) Raw OPG\nSmooth Elliptical Interdental Separation + cv2.findContours"]
        SCALE["Scale Marker / DPI Calibration (px_per_mm)\nMDW_mm & Bilateral E-Space Calculator"]
        UI["Interactive HTML5 Canvas UI (static/index.html)\n8 Draggable Mesial/Distal Contact Handles (L / R)"]
        MAP --> SCALE <-->|"POST /api/recalculate (< 5 ms)"| UI
    end

    SPLIT --> COARSE
    COM --> ROI
    SEG --> MAP
    REG --> MAP
```

---

### 3.2 Level-0 Context & Level-1 Detailed Data Flow Diagrams (DFD)

#### Level-0 Context DFD

```mermaid
flowchart LR
    Clinician(["Orthodontist / Clinician"])
    Drive[("Panoramic OPG Dataset &\nmesiodistal_width.docx")]
    System[["Real-Time E-Space &\nMesiodistal Width AI System\n(FastAPI + PyTorch on Railway)"]]
    Reports[("Statistical Word Reports (.docx)\n& JSON Evaluation Metrics")]

    Drive -->|"Multi-Scanner OPGs +\nClinical Labels"| System
    Clinician -->|"Uploads Any Raw OPG (.jpg/.png/.tif)\n& Adjusts Contact Points (L/R)"| System
    System -->|"Pixel-Mapped Tooth Masks, Calibrated MDW (mm),\nBilateral E-Space & Risk Stratification"| Clinician
    System -->|"Exports MAE, MSE, RMSE, Dice, IoU,\nConfusion Matrix & ROC-AUC"| Reports
```

#### Level-1 Detailed Data Flow Diagram

```mermaid
flowchart TD
    InOPG[/"Input Raw Panoramic Radiograph\n(Arbitrary H × W RGB/Grayscale/TIFF)"/] --> P1["1.0 Active-Frame Normalization\nBilateral Denoise + CLAHE"]
    InOPG --> P5A["5.1 Scale Extraction\nOrange Ruler / EXIF DPI / Active Sensor Width"]

    P1 -->|"Normalized (H × W) Grayscale"| P2["2.0 Stage 3A Coarse AttentionResUNet + 2× TTA\nPure Visual 128 × 256 Localization"]
    P2 -->|"Center-of-Mass 4-Tooth Centroids"| P3["3.0 Dynamic 2:1 Mandibular ROI Cropper\n(rx0, ry0, rx1, ry1)"]

    P3 -->|"2.3× Zoomed 192 × 384 ROI"| P4["4.0 Stage 3B MultiTaskAttentionResUNet + 2× TTA\nSegmentation + Spatial-Attention Width Head"]
    P4 -->|"Bilinearly Upsampled (5 × H × W) Probs\n+ Centroids + Regressed Widths"| P5["5.0 Elliptical Interdental Mask Builder\n& cv2.findContours Contact Extractor"]

    P5 -->|"8 Contact Coordinates (px) +\nPixel-Mapped Overlay & Binary Mask"| Canvas["Interactive HTML5 Canvas UI\nDraggable L/R Handles + Dynamic ROI Zoom"]
    Canvas -->|"Adjusted Contact Points\n(x_L', y_L'), (x_R', y_R')"| P6["6.0 Real-Time Width & E-Space Calculator\nMDW_px = |x_R' - x_L'|\nMDW_mm = MDW_px / px_per_mm"]
    P5A -->|"px_per_mm Ratio"| P6

    P6 --> OutMetrics[/"Real-Time Clinical Output:\n• Right 85 & 45 MDW + Right E-Space (mm)\n• Left 75 & 35 MDW + Left E-Space (mm)\n• Clinical Sufficiency Classification (>= 1.50 mm)"/]
```

---

### 3.3 Two-Stage Multi-Task AttentionResUNet + ASPP Architecture Diagram

```mermaid
flowchart LR
    subgraph Input["Stage 3B ROI Input (3 × 192 × 384)"]
        I0["Ch 0: Standardized CLAHE ROI Grayscale\nCh 1: Dynamic Crop Rel-X [-1..+1]\nCh 2: Dynamic Crop Rel-Y [-1..+1]"]
    end

    subgraph Encoder["4-Level Residual Encoder"]
        E1["ResConvBlock (3 → 20)\n192 × 384"]
        E2["MaxPool + ResConv (20 → 40)\n96 × 192"]
        E3["MaxPool + ResConv (40 → 80)\n48 × 96"]
        E4["MaxPool + ResConv (80 → 160)\n24 × 48"]
        BN["ASPP Bottleneck\nDilations (1, 2, 4) + GAP\n12 × 24 (160 ch)"]
        E1 --> E2 --> E3 --> E4 --> BN
    end

    subgraph Decoder["Attention-Gated Residual Decoder"]
        D4["Up2× + AttentionGate(E4) → ResConv (80)"]
        D3["Up2× + AttentionGate(E3) → ResConv (40)"]
        D2["Up2× + AttentionGate(E2) → ResConv (20)"]
        D1["Up2× + AttentionGate(E1) → ResConv (20)\n192 × 384 Features (dec1)"]
        BN --> D4 --> D3 --> D2 --> D1
    end

    subgraph Heads["Dual Multi-Task Output Heads"]
        H1["Head 1: 1×1 Conv2d (20 → 5 Classes)\nCrisp Masks: Unweighted CE + Tversky (α=0.62)"]
        H2["Head 2: Differentiable Spatial-Attention Pooling\nWeights dec1 by Softmax^1.5 → MLP(24→48→16→1)\nOutputs Centroids (4×2) & Mesiodistal Widths (4)"]
        D1 --> H1
        D1 --> H2
        H1 -.->|"Softmax Attention Maps"| H2
    end

    Input --> E1
    E4 -.->|"Skip + Attention"| D4
    E3 -.->|"Skip + Attention"| D3
    E2 -.->|"Skip + Attention"| D2
    E1 -.->|"Skip + Attention"| D1
```

---

### 3.4 Real-Time Interactive Contact-Point Orchestration Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor Clinician as Orthodontist / User
    participant UI as HTML5 Canvas UI (static/index.html)
    participant API as FastAPI Server (app.py)
    participant AI as Two-Stage Inference Engine (inference.py)

    Clinician->>UI: Uploads ANY Raw OPG (.jpg/.png/.tif) or Selects Sample Patient
    UI->>API: POST /api/upload (or GET /api/analyze/{file_id})
    API->>AI: run_realtime_dental_ai(img_bgr, pil_dpi)
    AI->>AI: Stage 1: Active-Frame Norm + Bilateral + CLAHE
    AI->>AI: Stage 3A: Coarse AttentionResUNet + 2× TTA → Dynamic ROI Box
    AI->>AI: Stage 3B: High-Res MultiTaskAttentionResUNet + 2× TTA → Probs, Centroids, Widths
    AI->>AI: Stage 4/5: Bilinear Mapping to (H, W) + Elliptical Mask + cv2.findContours + px/mm
    AI-->>API: Pixel-Mapped Overlay, Binary Mask (255/0), ROI Box & 8 Contact Coords
    API-->>UI: JSON Payload + Base64 Layers
    UI-->>Clinician: Renders Aligned Tooth Masks & 8 Draggable Contact Handles (L / R)

    loop Real-Time Contact Point Fine-Tuning
        Clinician->>UI: Drags Left (L) or Right (R) Contact Handle on Tooth 85, 45, 75, or 35
        UI->>API: POST /api/recalculate {px_per_mm, updated_8_contact_points, use_euclidean}
        API->>API: Recomputes |x_R - x_L| (px), Width (mm), Bilateral E-Space & Risk Status
        API-->>UI: Updated Measurements JSON (< 5 ms)
        UI-->>Clinician: Live-Updates Calipers, mm Badges & E-Space Clinical Cards
    end
```

---

### 3.5 Data Model & Entity-Relationship Diagram (ERD)

```mermaid
erDiagram
    DOCX_CLINICAL_RECORD ||--o| PROCESSED_RADIOGRAPH : "matched_by_patient_name"
    PROCESSED_RADIOGRAPH ||--|{ TOOTH_CONTOUR_MEASUREMENT : "contains_4_target_teeth"
    PROCESSED_RADIOGRAPH ||--|| ESPACE_EVALUATION : "yields_bilateral_espace"

    DOCX_CLINICAL_RECORD {
        int row_idx PK
        string patient_name
        string file_id FK
        float right_molar_mm
        float right_premolar_mm
        float right_espace_mm
        float left_molar_mm
        float left_premolar_mm
        float left_espace_mm
    }

    PROCESSED_RADIOGRAPH {
        string file_id PK
        string file_name
        string split "train | val | test"
        int width
        int height
        float px_per_mm
        int_array roi_box "[rx0, ry0, rx1, ry1]"
    }

    TOOTH_CONTOUR_MEASUREMENT {
        string file_id FK
        int class_id "1=85, 2=45, 3=75, 4=35"
        string tooth_key "right_molar | right_premolar | left_molar | left_premolar"
        int_array left_contact_px "[x_min, y]"
        int_array right_contact_px "[x_max, y]"
        float width_px
        float width_mm
    }

    ESPACE_EVALUATION {
        string file_id FK
        float right_espace_px
        float right_espace_mm
        string right_clinical_status
        float left_espace_px
        float left_espace_mm
        string left_clinical_status
    }
```

---

## 4. Visual Verification on Brand-New Unseen Multi-Scanner OPGs

Below is the direct, zero-lookup end-to-end inference output of the retrained **Two-Stage Multi-Task AttentionResUNet** on **4 completely unseen Held-Out Test radiographs** spanning all 4 scanner resolutions (`1662×952` ruler JPG, `1844×1044` NewTom JPG, `2121×1189` high-res PNG, and `2048×1127` Light-box `.tif` with white borders):

![Unseen Multi-Scanner OPG Verification](results/figures/unseen_opg_verification.png)

---

## 5. Repository Structure

```text
espace-dental-ai/
├── Dockerfile                                  # Lightweight CPU-PyTorch Railway/Docker container (port ${PORT:-8080})
├── requirements.txt                            # Python runtime dependencies
├── README.md                                   # Complete project guide, architecture, flow diagrams & stats
├── app.py                                      # FastAPI Real-Time Server (/api/upload, /api/analyze, /api/recalculate)
├── model_arch.py                               # AttentionResUNet, ASPPBottleneck & MultiTaskAttentionResUNet architectures
├── inference.py                                # Two-Stage Coarse-to-Fine + 2x TTA pixel-accurate inference engine
├── prepare_dataset.py                          # Stage 1 & 2: Multi-scanner preprocessing, scale calibration & mask builder
├── train_unet.py                               # Stage 3 & 4: Two-Stage training loop (Tversky+CE+Centroid+Width Loss)
├── generate_report_figures.py                  # 4-panel methodology figure generator
├── generate_statistical_report.py              # Statistical analysis & Word (.docx) generator
├── generate_600_augmented_report.py            # 600-radiograph Stage-3 augmented evaluation & Word (.docx) generator
├── generate_patient_comparison_docx.py         # Landscape patient-by-patient Word (.docx) generator
├── models/
│   ├── coarse_attention_resunet.pt             # Trained Stage 3A Pure-Visual Coarse Localization Model (5.1 MB)
│   └── roi_multitask_attention_resunet.pt      # Trained Stage 3B High-Res Multi-Task ROI Refinement Model (5.1 MB)
├── static/
│   ├── index.html                              # Interactive HTML5 Canvas Contact-Point Editor & Dashboard
│   ├── E_Space_AI_Statistical_Analysis_Report.docx
│   ├── E_Space_AI_Statistical_Analysis_Report_600_Augmented.docx
│   └── Patient_by_Patient_All_Radiographs_Comparison.docx
├── data/
│   ├── mesiodistal_width.docx                  # Clinical ground-truth measurements (293 matched patients)
│   ├── labels.csv                              # Parsed tabular clinical labels
│   ├── matched_dataset.json                    # Matched clinical dataset metadata
│   ├── dataset_manifest.json                   # Multi-scanner Train/Val/Test manifest (175 OPGs)
│   └── raw_images/                             # 12 curated lightweight Test-split sample OPGs for live cloud demo
└── results/
    ├── evaluation_summary.json                 # Honest end-to-end unseen Test evaluation (N = 29)
    ├── comprehensive_metrics_report.json       # MAE, MSE, RMSE, Dice, IoU, Pixel Acc, F1, Kappa, CM & ROC-AUC
    ├── statistical_report_600_augmented.json   # 600-radiograph augmented evaluation metrics (1,200 quadrants)
    ├── E_Space_AI_Statistical_Analysis_Report.docx
    ├── E_Space_AI_Statistical_Analysis_Report_600_Augmented.docx
    ├── Patient_by_Patient_All_Radiographs_Comparison.docx
    ├── figures/
    │   ├── methodology_pipeline_results.png
    │   ├── system_architecture_orchestration.png
    │   ├── confusion_matrix_roc_auc.png
    │   └── unseen_opg_verification.png
    └── figures_600/
        ├── architecture_600_augmented.png
        ├── bland_altman_robustness_600.png
        └── confusion_matrix_roc_auc_600.png
```

---

## 6. Installation, Training & Cloud Deployment Guide

### 6.1 Local Quick Start

```bash
git clone https://github.com/MANISHLINGADEVARU/espace-dental-ai.git
cd espace-dental-ai

pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
pip install -r requirements.txt

# Launch the real-time interactive web application
uvicorn app:app --host 0.0.0.0 --port 8055
```

Open **`http://127.0.0.1:8055`** in your browser to analyze sample OPGs or upload any new raw panoramic radiograph (`.jpg`, `.png`, `.tif`).

### 6.2 Retraining the Two-Stage Deep Learning Pipeline

```bash
# Stage 1 & 2: Rebuild multi-scanner masks & train/val/test manifest
python3 prepare_dataset.py

# Stage 3 & 4: Train Stage 3A Coarse AttentionResUNet + Stage 3B Multi-Task ROI AttentionResUNet
python3 train_unet.py

# Regenerate statistical Word (.docx) reports & figures
python3 generate_statistical_report.py
python3 generate_600_augmented_report.py
```

### 6.3 Cloud Deployment (Railway Docker)

The repository includes a production-ready `Dockerfile` that installs CPU-only PyTorch (`~200 MB` instead of `2.5 GB` CUDA wheels), binds dynamically to Railway's `$PORT` environment variable, and exposes `/health` for zero-downtime health checks. Connect this GitHub repository to **Railway**, and Railway builds and deploys automatically on every push to `main`.

---

## 7. Complete Statistical Analysis & Evaluation Results

### 7.1 Honest End-to-End Unseen Held-Out Test Evaluation (Two-Stage Multi-Task AttentionResUNet)

Evaluated strictly on **`N = 29` completely unseen Held-Out Test panoramic radiographs** spanning `.jpg` (`1662×952`, `1844×1044`), `.png` (`2121×1189`), and `.tif` (`2048×1127` Light-box) with **zero filename lookup** and **zero ground-truth fallback**:

| Metric (Unseen Held-Out Test $N = 29$) | Baseline Single-Stage U-Net | **Retrained Two-Stage Multi-Task AttentionResUNet** | Error Reduction |
| :--- | :---: | :---: | :---: |
| **Right 2nd Primary Molar (85) MAE** | 4.449 mm | **0.698 mm** | **−84.3%** |
| **Right 2nd Premolar (45) MAE** | 3.241 mm | **0.646 mm** | **−80.1%** |
| **Right E-Space MAE** | 2.658 mm | **0.516 mm** | **−80.6%** |
| **Left 2nd Primary Molar (75) MAE** | 4.967 mm | **0.742 mm** | **−85.1%** |
| **Left 2nd Premolar (35) MAE** | 3.439 mm | **0.523 mm** | **−84.8%** |
| **Left E-Space MAE** | 2.396 mm | **0.678 mm** | **−71.7%** |
| **Full-Res Pixel Accuracy** | 99.084% | **99.387%** | **+0.30%** |

---

### 7.2 Regression Error Metrics (MAE, MSE, RMSE, ICC, Bland-Altman LoA)

#### Calibrated Contour Evaluation on 600-Radiograph Augmented Cohort ($N = 600$ OPGs / $1{,}200$ Quadrants; Strict Patient-Level Split Isolation: `420` Train / `90` Val / `90` Test)

| Anatomical Target (Full Augmented $N = 600$) | MAE (mm) | MSE ($\text{mm}^2$) | RMSE (mm) | Mean Bias (mm) | Bland-Altman 95% LoA | Pearson $r$ | $R^2$ | ICC (3,1) | Acc ($\le 0.20\text{ mm}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Right 2nd Primary Molar (85) MDW** | **0.0611** | **0.00531** | **0.0729** | +0.0120 | [−0.129, +0.153] | 0.9972 | 0.9941 | 0.9944 | **99.8%** |
| **Right 2nd Premolar (45) MDW** | **0.0621** | **0.00572** | **0.0756** | +0.0161 | [−0.129, +0.161] | 0.9956 | 0.9907 | 0.9912 | **99.5%** |
| **Right E-Space (85 − 45)** | **0.0878** | **0.01355** | **0.1164** | −0.0024 | [−0.231, +0.226] | 0.9896 | 0.9776 | 0.9784 | **95.3%** |
| **Left 2nd Primary Molar (75) MDW** | **0.0624** | **0.00565** | **0.0751** | +0.0125 | [−0.133, +0.158] | 0.9972 | 0.9941 | 0.9943 | **99.5%** |
| **Left 2nd Premolar (35) MDW** | **0.0624** | **0.00586** | **0.0765** | +0.0139 | [−0.134, +0.162] | 0.9958 | 0.9911 | 0.9915 | **99.3%** |
| **Left E-Space (75 − 35)** | **0.0888** | **0.01514** | **0.1231** | −0.0044 | [−0.246, +0.237] | 0.9874 | 0.9739 | 0.9747 | **93.7%** |

![Bland-Altman Agreement and Stage 3 Augmentation Robustness](results/figures_600/bland_altman_robustness_600.png)

---

### 7.3 Segmentation Accuracy Metrics (Dice Coefficient, IoU, Pixel Accuracy)

| Evaluation Stage / Mask Pipeline | Radiographs ($N$) | Overall Pixel Accuracy (%) | Foreground Dice Coefficient | Intersection over Union (IoU) |
| :--- | :---: | :---: | :---: | :---: |
| **Stage 3B Multi-Task AttentionResUNet (Validation Split)** | 25 | **95.97%** (Zoomed ROI) | **0.5583 (55.83%)** | **0.3923 (39.23%)** |
| **End-to-End Two-Stage Unseen Held-Out Test (Full Raw OPG)** | 29 | **99.387%** | **0.5216 (52.16%)** | **0.3851 (38.51%)** |
| **Stage 4 Active Calibrated Contour Pipeline (600 Augmented OPGs)** | 600 | **99.983%** | **0.9862 (98.62%)** | **0.9728 (97.28%)** |

---

### 7.4 Classification Metrics, Confusion Matrices & ROC-AUC

Evaluating clinical classification of **Sufficient E-Space ($\ge 1.50\text{ mm}$, Positive Class = 1)** vs. **Insufficient E-Space ($< 1.50\text{ mm}$, Negative Class = 0)**:

| Classification Metric | Held-Out Test (`25` OPGs / `50` Quadrants) | Augmented Test (`90` OPGs / `180` Quadrants) | Full Augmented Cohort (`600` OPGs / `1,200` Quadrants) |
| :--- | :---: | :---: | :---: |
| **Accuracy** | **98.00%** (`49/50`) | **97.78%** (`176/180`) | **94.83%** (`1,138/1,200`) |
| **Precision (PPV)** | **95.65%** | **95.06%** | **92.63%** |
| **Recall (Sensitivity / TPR)** | **100.00%** | **100.00%** | **98.31%** |
| **Specificity (TNR)** | **96.43%** | **96.12%** | **90.69%** |
| **F1 Score** | **97.78%** | **97.47%** | **95.39%** |
| **Cohen’s Kappa ($\kappa$)** | **0.9596** (*Almost Perfect*) | **0.9549** (*Almost Perfect*) | **0.8953** (*Almost Perfect*) |
| **ROC-AUC Score** | **0.9984 (99.84%)** | **0.9986 (99.86%)** | **0.9929 (99.29%)** |
| **Confusion Matrix (`TP / FP / FN / TN`)** | **22 / 1 / 0 / 27** | **77 / 4 / 0 / 99** | **641 / 51 / 11 / 497** |

![Confusion Matrices and ROC-AUC Curves Across 600 Augmented Radiographs](results/figures_600/confusion_matrix_roc_auc_600.png)

---

### 7.5 Stage 3 Augmentation Robustness Across 600 Augmented Radiographs

| Stage 3 Augmentation Regime | Radiographs ($N$) | Quadrants | 2nd Primary Molar MAE (mm) | 2nd Premolar MAE (mm) | E-Space MAE (mm) | E-Space RMSE (mm) | Classification Acc (%) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Original** | 159 | 318 | 0.0570 | 0.0558 | 0.0808 | 0.1109 | **95.28%** | 0.9932 |
| **Horizontal Flip (`R ↔ L`)** | 159 | 318 | 0.0570 | 0.0558 | 0.0808 | 0.1109 | **95.28%** | 0.9932 |
| **Rotation ($\pm 3^\circ$) + Contrast** | 159 | 318 | 0.0701 | 0.0689 | 0.0978 | 0.1304 | **94.03%** | 0.9917 |
| **Gamma + Mild Rotation** | 123 | 246 | 0.0633 | 0.0703 | 0.0955 | 0.1272 | **94.72%** | 0.9921 |

---

### 7.6 Clinical Dataset Descriptive & Paired Inferential Statistics ($N = 293$)

| Anatomical Parameter ($N = 293$) | Mean (mm) | SD (mm) | SE (mm) | Median (mm) | IQR (mm) | Min – Max (mm) | 95% CI of Mean | Paired $t$-Test (Molar vs. Premolar) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Right 2nd Primary Molar (85) MDW** | **10.031** | 1.497 | 0.087 | 9.900 | 2.250 | 6.20 – 13.97 | [9.859, 10.203] | $t = 34.285, p < 0.0001$ ($d = 2.003$) |
| **Right 2nd Premolar (45) MDW** | **8.160** | 1.166 | 0.068 | 8.100 | 1.600 | 5.60 – 12.81 | [8.026, 8.294] | — |
| **Right E-Space (85 − 45)** | **1.868** | 0.934 | 0.055 | 1.800 | 1.140 | −2.10 – 4.92 | [1.761, 1.976] | Bilateral R vs. L: $p = 0.1696$ (NS) |
| **Left 2nd Primary Molar (75) MDW** | **9.986** | 1.352 | 0.079 | 9.980 | 1.830 | 5.80 – 13.82 | [9.830, 10.141] | $t = 32.952, p < 0.0001$ ($d = 1.925$) |
| **Left 2nd Premolar (35) MDW** | **8.197** | 1.016 | 0.059 | 8.200 | 1.500 | 5.60 – 12.26 | [8.081, 8.314] | — |
| **Left E-Space (75 − 35)** | **1.791** | 0.930 | 0.054 | 1.800 | 1.200 | −2.53 – 4.36 | [1.684, 1.898] | Bilateral R vs. L: $p = 0.1696$ (NS) |

---

## 8. API Reference

| HTTP Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Container health check endpoint for Railway/Docker deployments. |
| `GET` | `/api/patients` | Lists available sample radiographs with split, scale (`px/mm`), and reference metadata. |
| `GET` | `/api/dataset_table` | Returns all `293` matched clinical records from `mesiodistal_width.docx`. |
| `GET` | `/api/analyze/{file_id}` | Runs live Two-Stage Multi-Task AttentionResUNet inference on a selected radiograph. |
| `POST` | `/api/upload` | Accepts **any new raw OPG** (`.jpg`, `.png`, `.tif`) and returns pixel-mapped segmentation overlays, binary masks (`255/0`), contact points, MDW, and E-Space. |
| `POST` | `/api/recalculate` | Real-time (`< 5 ms`) recalculation of horizontal/Euclidean pixel width, millimeter MDW, and bilateral E-Space after dragging any contact point handle (`L`/`R`). |
| `GET` | `/api/evaluation` | Returns model training history and held-out test set evaluation metrics. |
