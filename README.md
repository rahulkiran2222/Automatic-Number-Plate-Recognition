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

# 🔍 ANPR — Automatic Number Plate Recognition

A full computer vision pipeline for detecting and reading vehicle number plates
from images and videos.

## Features
- 📷 **Image detection** — upload any photo, get plates highlighted and read instantly
- 🎬 **Video detection** — process MP4/AVI videos frame by frame
- ⚙️ **Adjustable confidence threshold** — tune detection sensitivity
- 📊 **Results table** — plate text + confidence scores

## Models
| Model | Role |
|-------|------|
| YOLOv8 | Detects licence plate bounding boxes |
| PaddleOCR | Reads text from each detected plate |

## Tech Stack
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)
- [Gradio](https://gradio.app)

## Local Setup
```bash
pip install -r requirements.txt
python app.py
```
