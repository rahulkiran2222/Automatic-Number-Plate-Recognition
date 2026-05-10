---
title: ANPR Number Plate Recognition
emoji: 🔍
colorFrom: cyan
colorTo: blue
sdk: gradio
sdk_version: 4.20.0
app_file: app.py
pinned: false
license: mit
---

<div align="center">

```
╔═══════════════════════════════════════════════════════════════════╗
║                                                                   ║
║        ░█████╗░███╗░░██╗██████╗░██████╗░                         ║
║        ██╔══██╗████╗░██║██╔══██╗██╔══██╗                         ║
║        ███████║██╔██╗██║██████╔╝██████╔╝                         ║
║        ██╔══██║██║╚████║██╔═══╝░██╔══██╗                         ║
║        ██║░░██║██║░╚███║██║░░░░░██║░░██║                         ║
║        ╚═╝░░╚═╝╚═╝░░╚══╝╚═╝░░░░╚═╝░░╚═╝                         ║
║                                                                   ║
║     Automatic Number Plate Recognition System                     ║
║     A Production-Grade Two-Stage Deep Learning Pipeline           ║
║                                                                   ║
╚═══════════════════════════════════════════════════════════════════╝
```

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-FF6B35?style=for-the-badge&logo=pytorch&logoColor=white)](https://ultralytics.com)
[![PaddleOCR](https://img.shields.io/badge/PaddleOCR-v3.0-0062AD?style=for-the-badge&logo=paddlepaddle&logoColor=white)](https://github.com/PaddlePaddle/PaddleOCR)
[![Gradio](https://img.shields.io/badge/Gradio-4.20%2B-FF7C00?style=for-the-badge&logo=gradio&logoColor=white)](https://gradio.app)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.9%2B-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org)
[![License](https://img.shields.io/badge/License-MIT-00E5FF?style=for-the-badge)](LICENSE)
[![HuggingFace](https://img.shields.io/badge/🤗%20Hugging%20Face-Spaces-FFD21E?style=for-the-badge)](https://huggingface.co/spaces)

<br/>

> **A real-time, end-to-end Automatic Number Plate Recognition system combining  
> state-of-the-art object detection with multi-lingual optical character recognition,  
> deployable on CPU-only infrastructure with sub-second inference latency.**

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [System Architecture](#-system-architecture)
- [Technical Pipeline](#-technical-pipeline)
  - [Stage 1: Object Detection — YOLOv8](#stage-1-object-detection--yolov8)
  - [Stage 2: Optical Character Recognition — PaddleOCR](#stage-2-optical-character-recognition--paddleocr)
  - [Video Processing Sub-system](#video-processing-sub-system)
- [Model Details](#-model-details)
- [Implementation Deep Dive](#-implementation-deep-dive)
- [Performance Characteristics](#-performance-characteristics)
- [Installation & Local Setup](#-installation--local-setup)
- [Usage Guide](#-usage-guide)
- [Configuration Reference](#-configuration-reference)
- [Limitations & Known Issues](#-limitations--known-issues)
- [Extending the System](#-extending-the-system)
- [References & Literature](#-references--literature)

---

## 🔭 Overview

Automatic Number Plate Recognition (ANPR), also referred to as License Plate Recognition (LPR), is a computer vision methodology for reading vehicle registration plates from digital imagery. Originally developed in the United Kingdom in 1976 by the Police Scientific Development Branch, ANPR has evolved from specialized hardware-based systems into fully software-defined pipelines running on commodity processors.

This implementation constitutes a **two-stage deep learning pipeline** where:

1. A fine-tunable **YOLOv8** convolutional neural network localizes plate regions within an arbitrary input frame, producing axis-aligned bounding box proposals with associated confidence scores.
2. Each localized region is independently submitted to a **PaddleOCR** pipeline which performs sequential text detection, textline orientation classification, and character-sequence decoding via a Connectionist Temporal Classification (CTC) decoder.

The system is designed around **zero-GPU deployment** — the full pipeline operates on CPU with acceptable throughput for real-time single-stream processing, making it suitable for edge deployment, cloud inference, and educational demonstration.

### Key Contributions of This System

| Property | Description |
|---|---|
| **Modularity** | Detection and OCR are fully decoupled; either stage can be replaced independently |
| **No GPU Required** | Entire inference chain runs on CPU with `paddlepaddle` CPU builds |
| **Multi-modal Input** | Accepts both static images and video streams |
| **Configurable Sensitivity** | Runtime-adjustable confidence threshold without model reload |
| **Version-Robust OCR** | Handles both PaddleOCR v2 and v3 result schemas via fallback parsing |

---

## 🏗 System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        INPUT LAYER                              │
│                                                                 │
│   ┌──────────────┐              ┌──────────────────────────┐   │
│   │  Static Image│              │   Video Stream           │   │
│   │  JPG/PNG/WEBP│              │   MP4 / AVI / MOV / MKV  │   │
│   └──────┬───────┘              └────────────┬─────────────┘   │
│          │                                   │                  │
└──────────┼───────────────────────────────────┼──────────────────┘
           │                                   │
           ▼                                   ▼
┌──────────────────────┐           ┌───────────────────────────┐
│   PRE-PROCESSING     │           │   FRAME SAMPLER           │
│                      │           │                           │
│ • PIL → NumPy array  │           │ • Read frame at index t   │
│ • RGB → BGR (OpenCV) │           │ • Sample every N frames   │
│ • Shape validation   │           │ • Propagate last detection│
│                      │           │   to un-sampled frames    │
└──────────┬───────────┘           └────────────┬──────────────┘
           │                                    │
           └────────────────┬───────────────────┘
                            │
                            ▼
           ┌────────────────────────────────┐
           │    STAGE 1: PLATE DETECTION    │
           │                                │
           │         ┌──────────┐           │
           │  Image  │          │  BBoxes   │
           │ ───────►│ YOLOv8n  │─────────► │
           │         │          │  Scores   │
           │         └──────────┘           │
           │                                │
           │  Output: [(x1,y1,x2,y2,conf)]  │
           └────────────────┬───────────────┘
                            │
                            ▼
           ┌────────────────────────────────┐
           │       CROP & EXTRACT           │
           │                                │
           │  For each bounding box:        │
           │  img_bgr[y1:y2, x1:x2]        │
           └────────────────┬───────────────┘
                            │
                            ▼
           ┌────────────────────────────────┐
           │   STAGE 2: OCR RECOGNITION     │
           │                                │
           │  ┌─────────────────────────┐   │
           │  │ Text Region Detection   │   │
           │  │ (DBNet++ detector)      │   │
           │  └────────────┬────────────┘   │
           │               │                │
           │               ▼                │
           │  ┌─────────────────────────┐   │
           │  │ Orientation Classifier  │   │
           │  │ (ResNet-based, 4-class) │   │
           │  └────────────┬────────────┘   │
           │               │                │
           │               ▼                │
           │  ┌─────────────────────────┐   │
           │  │ Sequence Recognition    │   │
           │  │ (CRNN + CTC decoder)    │   │
           │  └────────────┬────────────┘   │
           │               │                │
           │  Output: [(text, confidence)]  │
           └────────────────┬───────────────┘
                            │
                            ▼
           ┌────────────────────────────────┐
           │      ANNOTATION & OUTPUT       │
           │                                │
           │  • Draw bounding boxes (cv2)   │
           │  • Overlay plate text labels   │
           │  • Build results dataframe     │
           │  • Return annotated image      │
           └────────────────────────────────┘
```

---

## 🔬 Technical Pipeline

### Stage 1: Object Detection — YOLOv8

#### Architectural Background

YOLO (You Only Look Once) represents a paradigmatic shift in object detection philosophy. Prior to YOLO (Redmon et al., 2016), dominant detection frameworks such as R-CNN and its derivatives adopted a two-stage approach: region proposal followed by per-proposal classification. While accurate, these architectures suffered from prohibitive inference latency (R-CNN: ~49 seconds per image; Fast R-CNN: ~2 seconds).

YOLO reformulated object detection as a **single-pass regression problem**: a single convolutional network simultaneously predicts bounding box coordinates and class probabilities across all spatial grid cells in one forward propagation.

**YOLOv8** (Ultralytics, 2023) introduces several architectural refinements over its predecessors:

```
YOLOv8 Architecture — Backbone + Neck + Head
══════════════════════════════════════════════

Input Image [H × W × 3]
        │
        ▼
┌───────────────────────────────────────────┐
│  BACKBONE — CSPDarknet with C2f modules   │
│                                           │
│  Conv → C2f → C2f → C2f → C2f            │
│  (Progressive feature downsampling:       │
│   /2 → /4 → /8 → /16 → /32)              │
│                                           │
│  Output: P3[H/8], P4[H/16], P5[H/32]    │
└───────────────────┬───────────────────────┘
                    │
                    ▼
┌───────────────────────────────────────────┐
│  NECK — PANet (Path Aggregation Network)  │
│                                           │
│  Top-down:  P5 → P4 → P3  (FPN path)     │
│  Bottom-up: P3 → P4 → P5  (PAN path)     │
│                                           │
│  Fuses multi-scale semantic features      │
└───────────────────┬───────────────────────┘
                    │
                    ▼
┌───────────────────────────────────────────┐
│  HEAD — Anchor-Free Detection             │
│                                           │
│  Decoupled heads at each scale:           │
│  • Regression branch → (x, y, w, h)      │
│  • Classification branch → P(class|obj)  │
│                                           │
│  No anchor boxes — uses Distribution     │
│  Focal Loss (DFL) for box regression     │
└───────────────────────────────────────────┘
```

#### Why YOLOv8 for ANPR?

| Property | Relevance to ANPR |
|---|---|
| **Single-pass inference** | Real-time plate detection without region proposal overhead |
| **Anchor-free head** | Better generalization to non-standard plate aspect ratios |
| **Small object detection** | P3 feature map (stride 8) preserves spatial resolution for distant plates |
| **Fine-tune ready** | Pre-trained COCO weights transfer well to plate-detection datasets |
| **CPU-deployable** | `yolov8n` (~3.2M params) fits comfortably in CPU inference budgets |

#### Inference Logic

```python
def detect_plates(img_bgr, conf_threshold):
    results = model(img_bgr, conf=conf_threshold, verbose=False)
    boxes = []
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])   # absolute pixel coords
            conf = float(box.conf[0])                  # objectness × class prob
            boxes.append((x1, y1, x2, y2, conf))
    return boxes
```

The `conf` value returned by YOLO is the **joint probability** `P(object) × P(class | object)`, already thresholded by the user-specified `conf_threshold`. Non-Maximum Suppression (NMS) is applied internally by Ultralytics with a default IoU threshold of 0.45 to eliminate redundant overlapping detections.

---

### Stage 2: Optical Character Recognition — PaddleOCR

#### System Overview

PaddleOCR is an open-source OCR toolkit built on PaddlePaddle, implementing a **three-stage serial pipeline**:

```
Plate Crop [H × W × 3]
        │
        ▼
┌──────────────────────────────┐
│  TEXT DETECTION              │
│                              │
│  Model: DBNet++              │
│  Output: Text region polygons│
│                              │
│  DBNet computes a probability│
│  map P where each pixel      │
│  indicates text likelihood.  │
│  Adaptive thresholding with  │
│  a learnable threshold map T │
│  produces binary text masks. │
│                              │
│  P(xi,yi) > T(xi,yi) → text  │
└──────────────┬───────────────┘
               │
               ▼
┌──────────────────────────────┐
│  ORIENTATION CLASSIFICATION  │
│                              │
│  Model: ResNet-based         │
│  Classes: 0°, 90°, 180°, 270°│
│                              │
│  Corrects skewed or inverted │
│  plate crops before feeding  │
│  into the recognition stage  │
└──────────────┬───────────────┘
               │
               ▼
┌──────────────────────────────┐
│  SEQUENCE RECOGNITION        │
│                              │
│  Model: CRNN                 │
│  (CNN feature extractor      │
│   + BiLSTM sequence model    │
│   + CTC decoder)             │
│                              │
│  CNN: MobileNetV3 backbone   │
│  LSTM: 2-layer bidirectional │
│  Decoder: Greedy CTC         │
│                              │
│  Output: character sequence  │
│          + confidence score  │
└──────────────────────────────┘
```

#### Connectionist Temporal Classification (CTC)

The recognition model outputs a probability distribution over the character vocabulary at each time step `t`. CTC introduces a **blank token** `ε` to handle variable-length character sequences from fixed-length feature sequences. The final string is decoded by:

1. Taking the most probable character at each time step (greedy decoding)
2. Collapsing consecutive identical characters
3. Removing blank tokens

```
Example: Raw CTC output path
─────────────────────────────
Time:    t1    t2    t3    t4    t5    t6    t7    t8
Output:  A     A     ε     B     ε     ε     C     C
         ↓
After collapse: A B C
After blank removal: ABC  ✓
```

#### PaddleOCR v3 API Changes

PaddleOCR v3.0 introduced **breaking API changes** from v2.x. This system implements robust dual-schema parsing:

```python
def read_plate(crop_bgr):
    results = ocr_engine.ocr(crop_bgr)
    texts = []
    for res in results:
        if hasattr(res, 'boxes'):
            # v3 schema: OCRResult objects with .boxes[].text and .boxes[].score
            for box in res.boxes:
                texts.append((box.text.strip().upper(), round(float(box.score), 3)))
        else:
            # v2 fallback: nested list [[polygon_pts, (text, score)], ...]
            for item in res:
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    text_conf = item[1]
                    if isinstance(text_conf, (list, tuple)) and len(text_conf) == 2:
                        text, confidence = text_conf
                        texts.append((str(text).strip().upper(), round(float(confidence), 3)))
    return texts
```

| Parameter (v2) | Status in v3 | Replacement |
|---|---|---|
| `use_angle_cls` | Deprecated | `use_textline_orientation=True` |
| `show_log` | Removed | Set env `GLOG_minloglevel=3` |
| `use_gpu` | Removed | CPU is default; GPU via `device='gpu'` |
| `lang` | Retained | Same usage |

---

### Video Processing Sub-system

Video ANPR presents unique engineering challenges compared to static image processing:

**1. Temporal Redundancy**: Adjacent video frames are highly correlated. Running full detection + OCR on every frame is computationally wasteful. The system implements **frame sampling** — running the full pipeline on every N-th frame, propagating the last known detection set to intermediate frames.

**2. Result Aggregation**: The same physical plate may be detected across many frames with varying OCR confidence due to motion blur, compression artifacts, and partial occlusion. The system maintains a **best-score dictionary** — for each unique plate string, only the highest-confidence OCR reading is retained.

```
Video Processing Flow
─────────────────────
Frame 0  → DETECT + OCR → plates: {"AB12CD": 0.94}   ← sampled
Frame 1  → propagate last_dets                         ← skipped
Frame 2  → propagate last_dets                         ← skipped
Frame 3  → propagate last_dets                         ← skipped
Frame 4  → propagate last_dets                         ← skipped
Frame 5  → DETECT + OCR → plates: {"AB12CD": 0.97}   ← sampled (score updated)
Frame 6  → propagate last_dets                         ← skipped
...
Final unique plates: {"AB12CD": 0.97}
```

**3. Temporal Smoothing**: By propagating last known annotations to un-sampled frames before writing to the output VideoWriter, the system produces **visually smooth annotated video** without flickering — detections appear to "stick" to the plate region even in unprocessed frames.

---

## 📊 Model Details

### YOLOv8 Model Variants

| Variant | Params | FLOPs | mAP50-95 (COCO) | CPU Latency¹ |
|---|---|---|---|---|
| `yolov8n` | 3.2M | 8.7G | 37.3 | ~80ms |
| `yolov8s` | 11.2M | 28.6G | 44.9 | ~220ms |
| `yolov8m` | 25.9M | 78.9G | 50.2 | ~480ms |
| `yolov8l` | 43.7M | 165.2G | 52.9 | ~810ms |
| `yolov8x` | 68.2M | 257.8G | 53.9 | ~1240ms |

> ¹ Approximate inference time on Intel Core i7 CPU, single image 640×640

**This system defaults to `yolov8n`** for maximum CPU throughput. For production use-cases where accuracy is paramount, substituting `yolov8s` or a domain-specific fine-tuned model is strongly recommended.

### Fine-Tuning Recommendation

For significantly improved plate-specific detection accuracy, the base weights can be replaced with a fine-tuned model. The YOLO training API accepts:

```python
# Fine-tune on a licence plate dataset
from ultralytics import YOLO

model = YOLO("yolov8n.pt")          # Load pretrained weights
model.train(
    data="license_plates.yaml",     # Dataset config (Roboflow export format)
    epochs=50,
    imgsz=640,
    batch=16,
    name="anpr_finetune",
)
```

Public datasets suitable for fine-tuning:

| Dataset | Source | Plates | Regions |
|---|---|---|---|
| License Plate Recognition | Roboflow Universe | ~24,000 | Multi-region |
| OpenALPR Benchmark | GitHub/openalpr | ~3,500 | US/EU |
| CCPD (Chinese) | arXiv:1804.01438 | ~250,000 | China |
| UFPR-ALPR | UFPR Lab | ~4,500 | Brazil |

### PaddleOCR Recognition Models

PaddleOCR's `en` language configuration loads a MobileNetV3-based CRNN trained on synthetic English text data with real-world augmentations:

| Component | Architecture | Parameters |
|---|---|---|
| Text Detector | DBNet++ | ~4.7M |
| Orientation Classifier | ResNet-18 | ~11M |
| Text Recognizer | CRNN (MobileNetV3 + BiLSTM) | ~2.7M |

---

## 💻 Implementation Deep Dive

### Coordinate System & Bounding Box Convention

YOLO outputs bounding boxes in `xyxy` format (absolute pixel coordinates):

```
(0,0) ─────────────────── (W,0)
  │                          │
  │    (x1,y1)────────┐      │
  │       │   PLATE   │      │
  │       └────────(x2,y2)   │
  │                          │
(0,H) ─────────────────── (W,H)
```

The crop is extracted as: `img_bgr[y1:y2, x1:x2]` — a NumPy slice that creates a view (zero-copy) of the original frame array, minimizing memory overhead.

### Annotation Rendering

OpenCV is used for all visual annotation. The label rendering uses a **filled rectangle as text background** to ensure legibility across arbitrary background colours:

```python
def draw_annotations(img_bgr, detections, ocr_map):
    for i, (x1, y1, x2, y2, conf) in enumerate(detections):
        # 1. Draw plate bounding box in cyan (BGR: 0, 229, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 229, 255), 2)

        # 2. Measure text dimensions for background rectangle
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)

        # 3. Fill background rectangle above the bounding box
        cv2.rectangle(img, (x1, y1 - th - 12), (x1 + tw + 8, y1), (0, 229, 255), -1)

        # 4. Render black text on cyan background
        cv2.putText(img, label, (x1 + 4, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,0,0), 2)
```

### Colour Space Pipeline

A subtle but critical implementation detail: **OpenCV operates in BGR** while **PIL and Gradio operate in RGB**. The pipeline must perform two explicit conversions:

```
PIL Image (RGB)
      │
      │  np.array(pil_image.convert("RGB"))
      ▼
NumPy RGB array
      │
      │  cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
      ▼
NumPy BGR array  ──► YOLO inference ──► OpenCV annotation
      │
      │  cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
      ▼
NumPy RGB array
      │
      │  Image.fromarray(annotated_rgb)
      ▼
PIL Image (RGB)  ──► Gradio display
```

Missing either conversion produces images with red and blue channels swapped — a common and visually obvious bug.

---

## ⚡ Performance Characteristics

### Latency Breakdown (Approximate, CPU)

| Stage | Operation | Typical Latency |
|---|---|---|
| Pre-processing | PIL decode + colour convert | 5–15 ms |
| Detection | YOLOv8n forward pass (640×640) | 60–120 ms |
| Crop extraction | NumPy slice per detection | < 1 ms |
| OCR per plate | PaddleOCR full pipeline | 150–400 ms |
| Annotation | OpenCV drawing | < 5 ms |
| **Total (1 plate)** | | **~220–540 ms** |
| **Total (3 plates)** | | **~520–1200 ms** |

### Throughput for Video Processing

With default frame skip `N=5` on a 30fps video:
- **Effective detection rate**: 6 fps
- **Annotation rate**: 30 fps (propagated frames are just drawing, no inference)
- **Wall-clock processing speed**: approximately 0.5–1.5× real-time on modern CPU

### Memory Footprint

| Component | Model Weights | Runtime RAM |
|---|---|---|
| YOLOv8n | ~6.2 MB | ~200 MB |
| PaddleOCR (3 models) | ~80 MB | ~400 MB |
| **Total** | **~86 MB** | **~600 MB** |

---

## 🛠 Installation & Local Setup

### Prerequisites

- Python 3.10 or higher
- pip 23+
- 1 GB free RAM minimum (2 GB recommended)
- No GPU required

### Step 1: Clone or Download

```bash
git clone [https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE_NAME](https://huggingface.co/spaces/RahulGK/AutomaticNumberPlateRecognition)
cd AutomaticNumberPlateRecognition
```

### Step 2: Create Virtual Environment (Recommended)

```bash
python -m venv venv

# Activate on Linux/macOS:
source venv/bin/activate

# Activate on Windows:
venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

> ⚠️ **Note:** `paddlepaddle` and `paddleocr` are large packages (~1.5 GB combined download). Installation may take several minutes.

### Step 4: Run

```bash
python app.py
```

The application will be available at `http://localhost:7860`.

### requirements.txt

```
gradio>=4.20.0
ultralytics>=8.1.0
paddlepaddle>=3.0.0
paddleocr>=3.0.0
opencv-python-headless>=4.9.0
Pillow>=10.2.0
numpy>=1.24.0
```

---

## 📖 Usage Guide

### Image Detection

```
1. Navigate to the "📷 Image Detection" tab
2. Upload an image (JPG, PNG, or WEBP)
3. Adjust the Confidence Threshold slider:
   - Lower (0.10–0.30): More detections, higher false positive rate
   - Higher (0.50–0.90): Fewer detections, lower false positive rate
4. Click "▶ Detect Plates"
5. View the annotated image and results table
```

### Video Detection

```
1. Navigate to the "🎬 Video Detection" tab
2. Upload a video (MP4, AVI, MOV, MKV)
3. Set Confidence Threshold (same logic as above)
4. Set "Process Every N Frames":
   - N=1:  Maximum accuracy, slowest processing
   - N=5:  Good balance (default)
   - N=15: Fast processing, may miss fast-moving plates
5. Click "▶ Process Video"
6. Download the annotated output video
7. Review the unique plates table
```

### Interpreting Confidence Scores

| Score Range | Interpretation | Recommended Action |
|---|---|---|
| > 0.90 | High confidence — very reliable | Trust the reading |
| 0.70–0.90 | Good confidence — usually correct | Cross-check if critical |
| 0.50–0.70 | Moderate — some uncertainty | Manual verification advised |
| < 0.50 | Low confidence — likely error | Discard or retry with clearer image |

---

## ⚙️ Configuration Reference

### Detection Parameters

| Parameter | Type | Default | Range | Effect |
|---|---|---|---|---|
| `conf_threshold` | float | 0.30 | 0.10–0.95 | Minimum YOLO confidence to accept a detection |
| `frame_skip` | int | 5 | 1–30 | Sample every N-th video frame for inference |

### Model Swap (app.py line 15)

```python
# Default — general object detector, no plate-specific fine-tuning
model = YOLO("yolov8n.pt")

# Recommended for production — fine-tuned on licence plate dataset
model = YOLO("license_plate_detector.pt")   # drop your .pt file here

# Higher accuracy at the cost of speed
model = YOLO("yolov8s.pt")   # or yolov8m.pt
```

### YOLO Internal Parameters (can be passed to model())

```python
results = model(
    img_bgr,
    conf=conf_threshold,   # confidence threshold
    iou=0.45,              # NMS IoU threshold
    imgsz=640,             # inference image size
    half=False,            # FP16 (GPU only)
    verbose=False,         # suppress stdout logging
)
```

---

## ⚠️ Limitations & Known Issues

### Detection Limitations

| Scenario | Impact | Mitigation |
|---|---|---|
| **Motion blur** | OCR accuracy degrades significantly | Use higher frame rate source or motion deblur pre-processing |
| **Oblique angles > 30°** | Plate may not be detected or OCR fails | Perspective correction (homography) as pre-processing step |
| **Partial occlusion** | Missed or truncated plate readings | No automated mitigation; manual review required |
| **Night / low light** | Detection confidence drops | Histogram equalization or CLAHE pre-processing |
| **Non-Latin scripts** | PaddleOCR `en` model fails | Change `lang` parameter to appropriate script |
| **Novelty plate fonts** | OCR errors on decorative characters | Domain-specific OCR fine-tuning required |
| **Stacked plates** | May be detected as single region | Post-processing split heuristics |

### System Limitations

- **No temporal tracking**: The system treats each frame independently — the same plate may appear with different strings across frames if OCR confidence varies. Full tracking (e.g., Deep SORT) would address this.
- **Single-class detection**: `yolov8n.pt` is trained on COCO (80 classes), not specifically on plates. Without fine-tuning, detection relies on visual similarity to COCO training data.
- **Fixed input resolution**: YOLOv8 resizes input to 640×640 internally. Very high-resolution inputs (> 4K) may lose fine detail after downscaling, reducing detection of small distant plates.

---

## 🚀 Extending the System

### Adding Deep SORT Tracking

For coherent vehicle tracking across video frames (preventing duplicate plate entries):

```python
from deep_sort_realtime.deepsort_tracker import DeepSort

tracker = DeepSort(max_age=30, n_init=3, max_cosine_distance=0.3)

# In the video loop:
detections_for_tracker = [
    ([x1, y1, x2-x1, y2-y1], conf, "plate")
    for (x1, y1, x2, y2, conf) in detections
]
tracks = tracker.update_tracks(detections_for_tracker, frame=frame)

for track in tracks:
    if not track.is_confirmed():
        continue
    track_id = track.track_id
    ltrb = track.to_ltrb()   # (left, top, right, bottom)
```

### Replacing OCR with TrOCR

Microsoft's TrOCR (Transformer OCR) offers an alternative recognition backbone with strong performance on printed text:

```python
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-printed")
trocr_model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-printed")

def trocr_read(crop_pil):
    pixel_values = processor(crop_pil, return_tensors="pt").pixel_values
    generated_ids = trocr_model.generate(pixel_values)
    return processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
```

### Database Logging

Extend the pipeline to persist results to SQLite:

```python
import sqlite3, datetime

conn = sqlite3.connect("plates.db")
conn.execute("""
    CREATE TABLE IF NOT EXISTS detections (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT,
        plate_text TEXT,
        det_confidence REAL,
        ocr_confidence REAL,
        source_file TEXT
    )
""")

def log_plate(plate_text, det_conf, ocr_conf, source):
    conn.execute(
        "INSERT INTO detections VALUES (NULL, ?, ?, ?, ?, ?)",
        (datetime.datetime.now().isoformat(), plate_text, det_conf, ocr_conf, source)
    )
    conn.commit()
```

---

<div align="center">

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Built with  YOLOv8 · PaddleOCR · Gradio · OpenCV
  Hosted on   Hugging Face Spaces
  License     MIT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

*If this project helped you, consider starring ⭐ the repository.*

</div>
