import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io
import time
import tempfile
import os
from ultralytics import YOLO
from paddleocr import PaddleOCR

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="ANPR System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');

/* Root variables */
:root {
    --bg: #0a0a0f;
    --surface: #111118;
    --surface2: #1a1a24;
    --accent: #00e5ff;
    --accent2: #ff6b35;
    --text: #e8e8f0;
    --muted: #6b6b80;
    --border: #2a2a38;
    --success: #00ff88;
    --warning: #ffcc00;
}

/* Global */
html, body, [data-testid="stAppViewContainer"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'Syne', sans-serif !important;
}

[data-testid="stHeader"] {
    background: transparent !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}

[data-testid="stSidebar"] * {
    color: var(--text) !important;
    font-family: 'Syne', sans-serif !important;
}

/* Headings */
h1, h2, h3, h4 {
    font-family: 'Syne', sans-serif !important;
    font-weight: 800 !important;
    letter-spacing: -0.03em;
}

/* Metric boxes */
[data-testid="stMetric"] {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    padding: 16px !important;
}

[data-testid="stMetricValue"] {
    color: var(--accent) !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 1.6rem !important;
}

[data-testid="stMetricLabel"] {
    color: var(--muted) !important;
    font-size: 0.75rem !important;
    text-transform: uppercase;
    letter-spacing: 0.1em;
}

/* Buttons */
.stButton > button {
    background: var(--accent) !important;
    color: #000 !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Space Mono', monospace !important;
    font-weight: 700 !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.05em;
    padding: 0.6rem 1.5rem !important;
    transition: all 0.2s ease !important;
}

.stButton > button:hover {
    background: #00b8d9 !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 20px rgba(0, 229, 255, 0.3) !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: var(--surface2) !important;
    border: 2px dashed var(--border) !important;
    border-radius: 12px !important;
    padding: 12px !important;
}

[data-testid="stFileUploader"]:hover {
    border-color: var(--accent) !important;
}

/* Tabs */
[data-testid="stTabs"] button {
    font-family: 'Space Mono', monospace !important;
    font-size: 0.8rem !important;
    letter-spacing: 0.05em;
    color: var(--muted) !important;
}

[data-testid="stTabs"] button[aria-selected="true"] {
    color: var(--accent) !important;
    border-bottom-color: var(--accent) !important;
}

/* Plate result card */
.plate-card {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-left: 4px solid var(--accent);
    border-radius: 10px;
    padding: 16px 20px;
    margin: 8px 0;
    font-family: 'Space Mono', monospace;
}

.plate-text {
    font-size: 1.8rem;
    font-weight: 700;
    color: var(--accent);
    letter-spacing: 0.15em;
}

.plate-meta {
    font-size: 0.75rem;
    color: var(--muted);
    margin-top: 6px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

/* Info box */
.info-box {
    background: rgba(0, 229, 255, 0.05);
    border: 1px solid rgba(0, 229, 255, 0.2);
    border-radius: 10px;
    padding: 14px 18px;
    font-size: 0.85rem;
    color: var(--text);
    margin: 12px 0;
}

/* Hero header */
.hero-header {
    padding: 2rem 0 1.5rem 0;
    margin-bottom: 1rem;
}

.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.8rem;
    font-weight: 800;
    letter-spacing: -0.04em;
    line-height: 1.1;
    background: linear-gradient(135deg, #ffffff 0%, var(--accent) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.hero-sub {
    color: var(--muted);
    font-size: 1rem;
    font-family: 'Space Mono', monospace;
    margin-top: 8px;
    letter-spacing: 0.02em;
}

.tag {
    display: inline-block;
    background: rgba(0, 229, 255, 0.1);
    border: 1px solid rgba(0, 229, 255, 0.3);
    color: var(--accent);
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    padding: 3px 10px;
    border-radius: 20px;
    margin-right: 6px;
    margin-top: 10px;
    letter-spacing: 0.08em;
}

/* Slider */
.stSlider [data-testid="stSlider"] {
    color: var(--accent) !important;
}

/* Divider */
hr {
    border-color: var(--border) !important;
    margin: 1.5rem 0 !important;
}

/* Spinner */
.stSpinner > div {
    border-top-color: var(--accent) !important;
}

/* Expander */
[data-testid="stExpander"] {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
}

/* Image captions */
[data-testid="caption"] {
    color: var(--muted) !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.75rem !important;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# MODEL LOADING  (cached so it loads once)
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_models():
    """Load YOLOv8 (plate detector) and PaddleOCR."""
    # YOLOv8n trained on license-plate dataset from Roboflow Universe
    # Model auto-downloads on first run (~6 MB)
    model = YOLO("yolov8n.pt")          # fallback; swap with fine-tuned weights below
    # model = YOLO("license_plate_detector.pt")   # ← drop your fine-tuned weights here

    ocr = PaddleOCR(
        use_angle_cls=True,
        lang="en",
        show_log=False,
        use_gpu=False,
    )
    return model, ocr


# ─────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────
def detect_plates(image_np, model, conf_threshold=0.3):
    """Run YOLO inference and return bounding boxes."""
    results = model(image_np, conf=conf_threshold, verbose=False)
    boxes = []
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            boxes.append((x1, y1, x2, y2, conf))
    return boxes


def ocr_crop(crop_np, ocr_engine):
    """Run PaddleOCR on a cropped plate region."""
    result = ocr_engine.ocr(crop_np, cls=True)
    texts = []
    if result and result[0]:
        for line in result[0]:
            text, confidence = line[1]
            texts.append((text.strip().upper(), round(confidence, 3)))
    return texts


def draw_boxes(image_np, detections, ocr_results):
    """Draw bounding boxes + plate text on image."""
    img = image_np.copy()
    for i, (x1, y1, x2, y2, conf) in enumerate(detections):
        # Box
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 229, 255), 2)
        # Label background
        label_texts = ocr_results.get(i, [])
        plate_str = " ".join([t for t, _ in label_texts]) if label_texts else "PLATE"
        label = f"{plate_str}  [{conf:.0%}]"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (x1, y1 - th - 10), (x1 + tw + 8, y1), (0, 229, 255), -1)
        cv2.putText(img, label, (x1 + 4, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return img


def process_image(pil_image, model, ocr_engine, conf_threshold):
    """Full pipeline: PIL image → annotated image + results dict."""
    img_np = np.array(pil_image.convert("RGB"))
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    detections = detect_plates(img_bgr, model, conf_threshold)

    ocr_results = {}
    plate_data = []
    for i, (x1, y1, x2, y2, det_conf) in enumerate(detections):
        crop = img_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        texts = ocr_crop(crop, ocr_engine)
        ocr_results[i] = texts
        plate_str = " | ".join([t for t, _ in texts]) if texts else "—"
        ocr_conf = texts[0][1] if texts else 0.0
        plate_data.append({
            "plate": plate_str,
            "det_conf": det_conf,
            "ocr_conf": ocr_conf,
            "bbox": (x1, y1, x2, y2),
        })

    annotated_bgr = draw_boxes(img_bgr, detections, ocr_results)
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(annotated_rgb), plate_data


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding: 1rem 0 0.5rem 0;'>
        <div style='font-family: Syne, sans-serif; font-size: 1.3rem; font-weight: 800;
                    color: #00e5ff; letter-spacing: -0.02em;'>⚡ ANPR SYSTEM</div>
        <div style='font-family: Space Mono, monospace; font-size: 0.7rem;
                    color: #6b6b80; margin-top: 4px; letter-spacing: 0.08em;'>
            AUTOMATIC NUMBER PLATE RECOGNITION
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### ⚙️ Detection Settings")

    conf_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.1, max_value=0.95,
        value=0.30, step=0.05,
        help="Lower = more detections (more false positives). Higher = fewer but more certain."
    )

    st.markdown("---")
    st.markdown("#### 🧠 Models")

    st.markdown("""
    <div class='info-box'>
        <b>YOLOv8</b> — Plate detection<br>
        <b>PaddleOCR</b> — Text recognition<br>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### ℹ️ Tips")
    st.markdown("""
    - Use clear, well-lit images
    - Works best with front-facing plates
    - Supports JPG, PNG, WEBP
    - For video: MP4, AVI, MOV
    """)

    st.markdown("---")
    st.caption("Built with YOLOv8 · PaddleOCR · Streamlit")


# ─────────────────────────────────────────────
# MAIN CONTENT
# ─────────────────────────────────────────────

# Hero header
st.markdown("""
<div class='hero-header'>
    <div class='hero-title'>Number Plate<br>Recognition</div>
    <div class='hero-sub'>// detect · read · log</div>
    <div>
        <span class='tag'>YOLOv8</span>
        <span class='tag'>PaddleOCR</span>
        <span class='tag'>Computer Vision</span>
    </div>
</div>
""", unsafe_allow_html=True)

# Load models with spinner
with st.spinner("Loading AI models..."):
    try:
        model, ocr_engine = load_models()
        st.success("✅ Models loaded successfully", icon=None)
    except Exception as e:
        st.error(f"Failed to load models: {e}")
        st.stop()

st.markdown("---")

# ─── TABS ───
tab1, tab2, tab3 = st.tabs(["📷  IMAGE DETECTION", "🎬  VIDEO DETECTION", "📖  HOW IT WORKS"])

# ══════════════════════════════
# TAB 1 — IMAGE
# ══════════════════════════════
with tab1:
    st.markdown("#### Upload an Image")

    uploaded_file = st.file_uploader(
        "Drop an image here or click to browse",
        type=["jpg", "jpeg", "png", "webp"],
        key="image_upload"
    )

    if uploaded_file:
        pil_image = Image.open(uploaded_file)
        w, h = pil_image.size

        col1, col2 = st.columns(2, gap="large")

        with col1:
            st.markdown("**Original Image**")
            st.image(pil_image, use_container_width=True, caption=f"{w}×{h} px")

        with col2:
            st.markdown("**Detection Result**")
            with st.spinner("Running detection..."):
                t0 = time.time()
                annotated, plate_data = process_image(
                    pil_image, model, ocr_engine, conf_threshold
                )
                elapsed = time.time() - t0

            st.image(annotated, use_container_width=True,
                     caption=f"Processed in {elapsed:.2f}s")

        st.markdown("---")

        # Metrics row
        m1, m2, m3 = st.columns(3)
        m1.metric("Plates Detected", len(plate_data))
        m2.metric("Processing Time", f"{elapsed:.2f}s")
        m3.metric("Conf. Threshold", f"{conf_threshold:.0%}")

        st.markdown("---")

        # Results cards
        if plate_data:
            st.markdown("#### 🔍 Detected Plates")
            for i, pd_item in enumerate(plate_data):
                st.markdown(f"""
                <div class='plate-card'>
                    <div class='plate-text'>{pd_item['plate']}</div>
                    <div class='plate-meta'>
                        Plate #{i+1} &nbsp;·&nbsp;
                        Detection confidence: {pd_item['det_conf']:.1%} &nbsp;·&nbsp;
                        OCR confidence: {pd_item['ocr_conf']:.1%}
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class='info-box'>
                ⚠️ No number plates detected. Try lowering the confidence threshold
                in the sidebar, or use a clearer image.
            </div>
            """, unsafe_allow_html=True)

        # Download annotated image
        buf = io.BytesIO()
        annotated.save(buf, format="PNG")
        st.download_button(
            "⬇️ Download Annotated Image",
            data=buf.getvalue(),
            file_name="anpr_result.png",
            mime="image/png"
        )

    else:
        st.markdown("""
        <div class='info-box' style='text-align:center; padding: 2rem;'>
            📂 Upload an image above to get started
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════
# TAB 2 — VIDEO
# ══════════════════════════════
with tab2:
    st.markdown("#### Upload a Video")

    video_file = st.file_uploader(
        "Drop a video here or click to browse",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_upload"
    )

    frame_skip = st.slider(
        "Process every N frames",
        min_value=1, max_value=30,
        value=5, step=1,
        help="Higher = faster but misses some frames"
    )

    if video_file:
        # Save to temp file
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(video_file.read())
        tfile.flush()

        cap = cv2.VideoCapture(tfile.name)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25

        st.markdown(f"""
        <div class='info-box'>
            🎬 Video loaded — <b>{total_frames}</b> frames at <b>{fps:.0f}</b> fps
        </div>
        """, unsafe_allow_html=True)

        if st.button("▶  Run Detection on Video"):
            progress_bar = st.progress(0, text="Processing frames...")
            status_text = st.empty()

            all_plates = []
            preview_placeholder = st.empty()
            frame_idx = 0
            processed = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % frame_skip == 0:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pil_frame = Image.fromarray(rgb_frame)
                    annotated_frame, frame_plates = process_image(
                        pil_frame, model, ocr_engine, conf_threshold
                    )

                    for p in frame_plates:
                        all_plates.append({**p, "frame": frame_idx})

                    # Show preview every 10 processed frames
                    if processed % 10 == 0:
                        preview_placeholder.image(
                            annotated_frame,
                            caption=f"Frame {frame_idx}/{total_frames}",
                            use_container_width=True
                        )

                    processed += 1

                frame_idx += 1
                progress = min(frame_idx / max(total_frames, 1), 1.0)
                progress_bar.progress(progress, text=f"Processing frame {frame_idx}/{total_frames}")

            cap.release()
            os.unlink(tfile.name)

            progress_bar.empty()
            status_text.success(f"✅ Done! Processed {processed} frames.")

            st.markdown("---")
            vm1, vm2 = st.columns(2)
            vm1.metric("Total Plates Found", len(all_plates))
            vm2.metric("Frames Processed", processed)

            # Unique plates
            unique_plates = list({p["plate"] for p in all_plates if p["plate"] != "—"})
            if unique_plates:
                st.markdown("#### 🔍 Unique Plates Detected")
                for plate_str in unique_plates:
                    st.markdown(f"""
                    <div class='plate-card'>
                        <div class='plate-text'>{plate_str}</div>
                        <div class='plate-meta'>Detected across video frames</div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class='info-box'>
                    ⚠️ No plates detected in the video. Try a lower confidence threshold.
                </div>
                """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class='info-box' style='text-align:center; padding: 2rem;'>
            🎬 Upload a video above to get started
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════
# TAB 3 — HOW IT WORKS
# ══════════════════════════════
with tab3:
    st.markdown("#### How This System Works")

    st.markdown("""
    This ANPR system uses a **two-stage deep learning pipeline**:

    ---

    **Stage 1 — Plate Detection (YOLOv8)**

    YOLOv8 (You Only Look Once, version 8) is a real-time object detection model.
    It scans the entire image in one forward pass and predicts bounding boxes around
    licence plates. The model outputs:
    - Bounding box coordinates `(x1, y1, x2, y2)`
    - Confidence score for each detection

    ---

    **Stage 2 — Text Recognition (PaddleOCR)**

    Once a plate region is cropped from the image, PaddleOCR performs:
    1. **Text detection** — finds text regions inside the crop
    2. **Angle classification** — corrects skewed plates
    3. **Text recognition** — reads the characters using a CRNN model

    ---

    **Video Processing**

    For video, frames are sampled every N frames (configurable). Each sampled frame
    goes through the same two-stage pipeline. Results are aggregated across all frames
    to surface unique plates.

    ---

    **Tech Stack**
    """)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class='plate-card'>
            <div style='font-size:1.1rem; font-weight:700; color:#00e5ff;'>YOLOv8</div>
            <div class='plate-meta'>Object Detection · Ultralytics</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class='plate-card'>
            <div style='font-size:1.1rem; font-weight:700; color:#00e5ff;'>PaddleOCR</div>
            <div class='plate-meta'>Text Recognition · PaddlePaddle</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class='plate-card'>
            <div style='font-size:1.1rem; font-weight:700; color:#00e5ff;'>Streamlit</div>
            <div class='plate-meta'>Web Interface · Streamlit Inc.</div>
        </div>
        """, unsafe_allow_html=True)
