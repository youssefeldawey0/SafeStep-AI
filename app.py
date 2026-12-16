from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from PIL import Image
from ultralytics import YOLO

from preprocessing.preprocess import (
    enhance_image,
    calculate_histogram,
    detect_edges
)


# ==================================================
# Model paths
# ==================================================

ROOT = Path(__file__).resolve().parent

YOLO_PATH = ROOT / "models" / "best.pt"
ROAD_PATH = ROOT / "models" / "road_damage.pt"
DEPTH_PATH = ROOT / "models" / "depth_anything_v2"
LANE_PATH = ROOT / "models" / "lane_detection.keras"
lane_available = LANE_PATH.is_file()


# ==================================================
# Page configuration
# ==================================================

st.set_page_config(
    page_title="SafeStep AI",
    page_icon="🚶",
    layout="wide"
)

st.title("🚶 SafeStep AI")

st.caption(
    "Digital Image Processing | Obstacle Detection | "
    "Road Damage Detection | Relative Depth Estimation | Lane Segmentation"
)

st.info(
    "Academic research prototype. Detections and relative "
    "depth estimates may be incorrect. Do not rely on this "
    "application for safe navigation."
)


# ==================================================
# Load models
# ==================================================

@st.cache_resource(show_spinner="Loading Obstacle YOLO...")
def load_yolo(path):

    return YOLO(str(path))


@st.cache_resource(show_spinner="Loading Road Damage YOLO...")
def load_road_model(path):

    return YOLO(str(path))


@st.cache_resource(show_spinner="Loading Depth Anything V2...")
def load_depth(path):

    import torch

    from transformers import (
        pipeline,
        AutoImageProcessor,
        AutoModelForDepthEstimation
    )

    processor = AutoImageProcessor.from_pretrained(
        str(path),
        local_files_only=True
    )

    model = AutoModelForDepthEstimation.from_pretrained(
        str(path),
        local_files_only=True
    )

    model.eval()

    return pipeline(
        task="depth-estimation",
        model=model,
        image_processor=processor,
        device=0 if torch.cuda.is_available() else -1
    )


# ==================================================
# Model 4: U-Net lane segmentation (offline image analysis)
# ==================================================

@st.cache_resource(show_spinner="Loading Lane U-Net...")
def load_lane_model(path):
    import keras
    return keras.saving.load_model(str(path), compile=False)


def predict_lane_mask(image, threshold, normalization, lane_class):
    model = load_lane_model(LANE_PATH)
    shape = model.input_shape
    if isinstance(shape, list) or len(shape) != 4:
        raise ValueError(f"Unsupported model input: {shape}")
    _, height, width, channels = shape
    if channels not in (1, 3):
        raise ValueError(f"Expected channels-last input, got {shape}")
    h, w = image.shape[:2]
    if height is None or width is None:
        raise ValueError("Model has dynamic input dimensions; training size is required.")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB if channels == 3 else cv2.COLOR_BGR2GRAY)
    x = cv2.resize(rgb, (width, height)).astype(np.float32)
    if channels == 1:
        x = x[..., None]
    if normalization == "0 to 1":
        x /= 255.0
    elif normalization == "-1 to 1":
        x = x / 127.5 - 1.0
    pred = model.predict(x[None, ...], verbose=0)
    if isinstance(pred, (list, tuple, dict)):
        raise ValueError("Multiple model outputs require model-specific decoding.")
    pred = np.asarray(pred)[0]
    if not np.isfinite(pred).all():
        raise ValueError("Non-finite segmentation output")
    if pred.ndim == 3 and pred.shape[-1] > 1:
        if lane_class >= pred.shape[-1]:
            raise ValueError(f"Lane class must be below {pred.shape[-1]}")
        mask = np.argmax(pred, axis=-1) == lane_class
    else:
        if pred.ndim == 3 and pred.shape[-1] == 1:
            pred = pred[..., 0]
        if pred.ndim != 2:
            raise ValueError(f"Unsupported segmentation output: {pred.shape}")
        if pred.min() < 0 or pred.max() > 1:
            pred = 1 / (1 + np.exp(-np.clip(pred, -60, 60)))
        mask = pred >= threshold
    mask = cv2.resize(mask.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST)
    return mask, str(shape), str(model.output_shape)


def clean_lane_mask(mask):
    h, w = mask.shape
    roi = np.zeros_like(mask)
    cv2.fillPoly(roi, [np.array([(0,h-1),(int(.30*w),int(.48*h)),(int(.70*w),int(.48*h)),(w-1,h-1)], np.int32)], 255)
    mask = cv2.bitwise_and(mask, roi)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5,5),np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    out = np.zeros_like(mask)
    for i in range(1,n):
        if stats[i,cv2.CC_STAT_AREA] >= max(20, int(h*w*.00012)) and stats[i,cv2.CC_STAT_HEIGHT] >= h*.035:
            out[labels == i] = 255
    return out


CLASS_THRESHOLDS = {"person":.25,"vehicle_hazard":.40,"static_obstacle":.45,"curb":.40,"dog":.25,"stairs":.30,"cane":.25,"bench":.35,"bus_stop":.35}


def run_obstacles(detector, image):
    r = detector.predict(source=image, conf=min(confidence,.15) if class_filter else confidence,
                         iou=nms_iou, imgsz=inference_size, verbose=False)[0]
    if class_filter and r.boxes is not None:
        keep = [i for i,b in enumerate(r.boxes) if float(b.conf.item()) >= CLASS_THRESHOLDS.get(r.names[int(b.cls.item())], confidence)]
        r = r[keep]
    return r


def overlay_lanes(image, mask):
    output = image.copy()
    selected = mask > 0
    output[selected] = (0.25 * image[selected] + 0.75 * np.array([0, 255, 0])).astype(np.uint8)
    return output


# ==================================================
# Model availability
# ==================================================

if not YOLO_PATH.is_file():

    st.error(f"Missing model: {YOLO_PATH}")
    st.stop()


road_available = ROAD_PATH.is_file()

depth_available = (
    (DEPTH_PATH / "config.json").is_file()
    and (
        (DEPTH_PATH / "model.safetensors").is_file()
        or
        (DEPTH_PATH / "pytorch_model.bin").is_file()
    )
    and
    (DEPTH_PATH / "preprocessor_config.json").is_file()
)


# ==================================================
# Display image helper
# ==================================================

def display_image(image):

    if image.ndim == 2:

        st.image(
            image,
            use_container_width=True
        )

    else:

        st.image(
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
            use_container_width=True
        )


# ==================================================
# Before / After comparison
# ==================================================

def display_comparison(before, after):

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Before**")
        display_image(before)

    with col2:

        st.markdown("**After**")
        display_image(after)


# ==================================================
# Histogram comparison
# ==================================================

def display_histograms(before, after):

    h1 = calculate_histogram(before)
    h2 = calculate_histogram(after)

    histogram_df = pd.DataFrame({
        "Before": h1,
        "After": h2
    })

    histogram_df.index.name = "Intensity"

    st.line_chart(histogram_df)


# ==================================================
# Extract detections
# ==================================================

def extract_detections(result, model_name):

    records = []

    if result is None or result.boxes is None:
        return records

    for box in result.boxes:

        cls_id = int(box.cls[0].item())

        x1, y1, x2, y2 = (
            box.xyxy[0].tolist()
        )

        records.append({
            "Model": model_name,
            "Class": result.names[cls_id],
            "Confidence": round(
                float(box.conf[0].item()), 3
            ),
            "x1": float(x1),
            "y1": float(y1),
            "x2": float(x2),
            "y2": float(y2)
        })

    return records


# ==================================================
# Relative depth estimation
# ==================================================

def estimate_depth(original, original_rgb):

    depth_pipe = load_depth(DEPTH_PATH)

    depth_out = depth_pipe(original)

    if "predicted_depth" in depth_out:

        depth_map = (
            depth_out["predicted_depth"]
            .detach()
            .cpu()
            .numpy()
            .squeeze()
            .astype(np.float32)
        )

    else:

        depth_map = np.asarray(
            depth_out["depth"],
            dtype=np.float32
        )

    if depth_map.ndim != 2:
        raise ValueError("Invalid depth dimensions")

    if depth_map.shape != original_rgb.shape[:2]:

        depth_map = cv2.resize(
            depth_map,
            (
                original_rgb.shape[1],
                original_rgb.shape[0]
            ),
            interpolation=cv2.INTER_LINEAR
        )

    if not np.isfinite(depth_map).all():
        raise ValueError("Invalid depth values")

    low = float(np.min(depth_map))
    high = float(np.max(depth_map))

    if high - low <= 1e-6:
        raise ValueError("Depth map has no usable variation")

    if robust_depth:
        p2, p98 = np.percentile(depth_map, [2,98])
        if p98-p2 > 1e-6:
            low, high = p2, p98
    if depth_direction == "Lower values are closer":
        depth_map = -depth_map
        low, high = -high, -low
    if depth_scale == "Scene percentile rank":
        values, counts = np.unique(depth_map, return_counts=True)
        ranks = (np.cumsum(counts) - counts / 2) / depth_map.size
        scaled_depth = np.interp(depth_map.ravel(), values, ranks).reshape(depth_map.shape).astype(np.float32)
    else:
        scaled_depth = np.clip((depth_map-low)/(high-low),0,1)

    heat = cv2.applyColorMap(
        (scaled_depth * 255).astype(np.uint8),
        cv2.COLORMAP_INFERNO
    )

    return scaled_depth, heat


# ==================================================
# Calculate depth for detected regions
# ==================================================

def calculate_relative_depth(records, scaled_depth):

    h, w = scaled_depth.shape

    for row in records:

        x1 = max(0, min(w - 1, int(row["x1"])))
        y1 = max(0, min(h - 1, int(row["y1"])))

        x2 = max(x1 + 1, min(w, int(row["x2"])))
        y2 = max(y1 + 1, min(h, int(row["y2"])))

        xa = x1 + (x2 - x1) // 4
        xb = max(xa + 1, x2 - (x2 - x1) // 4)

        ya = y1 + (y2 - y1) // 4
        yb = max(ya + 1, y2 - (y2 - y1) // 4)

        region = scaled_depth[ya:yb, xa:xb]

        if region.size == 0:

            row["Relative depth score"] = None
            row["Proximity"] = "Unknown"

            continue

        score = float(np.percentile(region, 75) if depth_stat == "75th percentile" else np.median(region))

        row["Relative depth score"] = round(score, 3)

        if score >= depth_near:

            row["Proximity"] = "Near"

        elif score >= depth_medium:

            row["Proximity"] = "Medium"

        else:

            row["Proximity"] = "Far"

    return records


# ==================================================
# Combine the three models
# ==================================================

def combine_models(
    original_bgr,
    obstacle_result,
    road_result=None,
    scaled_depth=None,
    show_labels=True,
    show_conf=True
):

    combined = original_bgr.copy()

    records = extract_detections(
        obstacle_result,
        "Obstacle YOLO"
    )

    records.extend(
        extract_detections(
            road_result,
            "Road Damage YOLO"
        )
    )

    for idx, row in enumerate(records):

        row["Object"] = idx + 1
        row["Relative depth score"] = None
        row["Proximity"] = "Unknown"

    if scaled_depth is not None:

        records = calculate_relative_depth(
            records, scaled_depth
        )

    h, w = combined.shape[:2]

    for row in records:

        x1 = max(0, min(w - 1, int(row["x1"])))
        y1 = max(0, min(h - 1, int(row["y1"])))

        x2 = max(x1, min(w - 1, int(row["x2"])))
        y2 = max(y1, min(h - 1, int(row["y2"])))

        if row["Model"] == "Road Damage YOLO":

            color = (0, 0, 255)

        else:

            color = (0, 200, 0)

        cv2.rectangle(
            combined,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        parts = []

        if show_labels:
            parts.append(row["Class"])

        if show_conf:
            parts.append(f'{row["Confidence"]:.2f}')

        if row["Proximity"] != "Unknown":
            parts.append(row["Proximity"])

        label = " | ".join(parts)

        if label:

            font = cv2.FONT_HERSHEY_SIMPLEX

            (tw, th), baseline = cv2.getTextSize(
                label, font, 0.5, 1
            )

            tx = max(0, min(x1, w - tw - 6))
            ty = max(th + 6, y1)

            cv2.rectangle(
                combined,
                (tx, ty - th - 6),
                (min(w - 1, tx + tw + 6), ty + baseline),
                color,
                -1
            )

            cv2.putText(
                combined,
                label,
                (tx + 3, ty - 3),
                font,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

    return combined, records


# ==================================================
# Download image helper
# ==================================================

def download_image(label, image, filename):

    success, encoded = cv2.imencode(
        ".png", image
    )

    if success:

        st.download_button(
            label,
            data=encoded.tobytes(),
            file_name=filename,
            mime="image/png",
            on_click="ignore"
        )


# ==================================================
# Sidebar settings
# ==================================================

with st.sidebar:

    st.header("Settings")

    confidence = st.slider(
        "Obstacle detection confidence",
        0.05, 0.95, 0.35, 0.05
    )

    class_filter = st.checkbox("Class-specific confidence thresholds", True)
    nms_iou = st.slider("NMS IoU (when supported by model)", .10, .90, .40, .05)
    inference_size = st.selectbox("Inference resolution", [832, 1024, 640])
    compare_inputs = st.checkbox("Compare original and enhanced detections", True)
    road_input = st.radio("Road model input", ["original", "enhanced"])
    depth_stat = st.selectbox("Depth region statistic", ["Median", "75th percentile"])
    robust_depth = st.checkbox("Robust depth normalization", True)
    extra_enhance = st.checkbox("Use adaptive gamma / CLAHE (auto mode)", True)
    show_labels = st.checkbox(
        "Show class labels", True
    )

    show_conf = st.checkbox(
        "Show confidence scores", True
    )

    st.subheader("Road Damage Detection")

    use_road = st.checkbox(
        "Enable Road Damage YOLO",
        value=road_available,
        disabled=not road_available
    )

    road_confidence = st.slider(
        "Road damage confidence",
        0.05, 0.95, 0.25, 0.05,
        disabled=not use_road
    )

    use_depth = st.checkbox(
        "Enable Depth Anything V2",
        value=depth_available,
        disabled=not depth_available
    )

    st.subheader("Depth classification settings")
    depth_scale = st.selectbox("Depth score scale", ["Scene percentile rank", "Normalized inverse depth"], disabled=not use_depth)
    depth_direction = st.selectbox("Depth direction (diagnostic)", ["Higher values are closer", "Lower values are closer"], disabled=not use_depth)
    depth_medium, depth_near = st.slider("Medium / Near score thresholds (not confidence)", 0.0, 1.0, (0.35, 0.70), 0.05, disabled=not use_depth)
    st.caption("Scores describe relative depth, not model confidence or distance. Percentile rank compares pixels within this image.")

    st.subheader("Lane Detection")
    use_lane = st.checkbox("Enable Lane U-Net", value=lane_available, disabled=not lane_available)
    lane_threshold = st.slider("Lane mask threshold", 0.05, 0.95, 0.7, 0.05, disabled=not use_lane)
    lane_cleanup = st.checkbox("Clean lane mask (ROI + morphology)", True, disabled=not use_lane)
    lane_normalization = st.selectbox("Lane input normalization", ["0 to 1", "0 to 255", "-1 to 1"], disabled=not use_lane)
    lane_class = st.number_input("Lane class index (multiclass only)", min_value=0, value=1, step=1, disabled=not use_lane)

    show_preprocessing = st.checkbox(
        "Show preprocessing and edges", True
    )

    st.divider()

    # ==========================================
    # DIP Enhancement Lab
    # ==========================================

    st.header("DIP Enhancement Lab")

    dip_mode = st.radio(
        "Enhancement mode",
        ["auto", "manual", "off"],
        horizontal=True
    )

    dip_strength = st.slider(
        "Enhancement strength",
        0.0, 1.0, 0.5, 0.05
    )

    # ==========================================
    # Noise type
    # ==========================================

    st.subheader("1. Noise Reduction")
    ds = st.slider("Denoising strength",0.0,1.0,0.5,0.05,disabled=dip_mode != "manual")

    noise_type = st.selectbox(
        "Noise type",
        [
            "auto",
            "impulse",
            "gaussian",
            "speckle",
            "none"
        ],
        disabled=dip_mode == "off"
    )

    noise_methods = {

        "auto": [
            "none",
            "median",
            "weighted_mean",
            "gaussian",
            "frost",
            "lee",
            "kuan",
            "bilateral",
            "nlmeans"
        ],

        "impulse": [
            "median", "none"
        ],

        "gaussian": [
            "weighted_mean",
            "gaussian",
            "none"
        ],

        "speckle": [
            "frost",
            "lee",
            "kuan",
            "none"
        ],

        "none": ["none"]
    }

    dip_denoise = st.selectbox(
        "Denoising filter",
        noise_methods[noise_type],
        disabled=dip_mode != "manual"
    )

    # ==========================================
    # Brightness
    # ==========================================

    st.subheader("2. Brightness Enhancement")
    bs = st.slider("Brightness strength",0.0,1.0,0.5,0.05,disabled=dip_mode != "manual")

    dip_brightness = st.selectbox(
        "Brightness method",
        [
            "none",
            "additive",
            "multiplication", "gamma"
        ],
        index=1,
        disabled=dip_mode != "manual"
    )

    brightness_direction = st.radio(
        "Brightness direction",
        ["increase", "decrease"],
        horizontal=True,
        disabled=dip_mode != "manual"
    )

    # ==========================================
    # Contrast
    # ==========================================

    st.subheader("3. Contrast Enhancement")
    cs = st.slider("Contrast strength",0.0,1.0,0.5,0.05,disabled=dip_mode != "manual")

    dip_contrast = st.selectbox(
        "Contrast method",
        [
            "none",
            "equalize",
            "stretch",
            "clahe",
            "multiplication"
        ],
        index=1,
        disabled=dip_mode != "manual"
    )

    # ==========================================
    # Sharpening
    # ==========================================

    st.subheader("4. Image Sharpening")
    ss = st.slider("Sharpening strength",0.0,1.0,0.5,0.05,disabled=dip_mode != "manual")
    radius = st.slider("Sharpening radius",0.5,4.0,1.6,0.1,disabled=dip_mode != "manual")
    detail = st.slider("Detail threshold",0,20,3,disabled=dip_mode != "manual")

    dip_sharpen = st.selectbox(
        "Sharpening method",
        [
            "none",
            "unsharp",
            "laplacian", "high_boost"
        ],
        index=1,
        disabled=dip_mode != "manual"
    )

    # ==========================================
    # Edge Detection
    # ==========================================

    st.subheader("5. Canny Edge Detection")
    adaptive_canny = st.checkbox("Adaptive Canny thresholds",True,disabled=dip_mode != "auto")

    canny_low = st.slider(
        "Canny low threshold",
        0, 200, 50
    )

    canny_high = st.slider(
        "Canny high threshold",
        canny_low + 1, 255,
        max(150, canny_low + 1)
    )

    show_stage_histograms = st.checkbox(
        "Show histogram for each technique",
        True
    )

    yolo_input = st.radio(
        "YOLO input",
        ["original", "enhanced"],
        index=1,
        horizontal=True
    )

    st.divider()

    # ==========================================
    # Model status
    # ==========================================

    st.subheader("Model Status")

    st.success("Obstacle YOLO: Available")

    if road_available:

        st.success("Road Damage YOLO: Available")

    else:

        st.warning("Road Damage YOLO: Missing")

    if depth_available:

        st.success("Depth Anything V2: Available")

    else:

        st.warning("Depth Anything V2: Missing")

    if lane_available:
        st.success("Lane U-Net: Available")
    else:
        st.warning("Lane U-Net: Missing")


# ==================================================
# Input source
# ==================================================

st.subheader("Select Input Source")

input_source = st.radio(
    "Choose image source",
    ["Upload Image", "Open Camera"],
    horizontal=True
)

if input_source == "Upload Image":

    uploaded = st.file_uploader(
        "Upload a sidewalk image",
        type=["jpg", "jpeg", "png"]
    )

else:

    uploaded = st.camera_input(
        "Capture an image"
    )

    st.caption(
        "Still-image capture for academic analysis."
    )

if uploaded is None:

    st.write("Upload or capture an image to start.")

    st.stop()


# ==================================================
# Image preprocessing
# ==================================================

try:

    original = Image.open(uploaded).convert("RGB")

    original_rgb = np.asarray(original)

    original_bgr = cv2.cvtColor(
        original_rgb,
        cv2.COLOR_RGB2BGR
    )

    with st.spinner("Applying DIP techniques..."):

        enhanced_bgr, edges, stages, dip_report = (
            enhance_image(
                original_bgr,
                mode=dip_mode,
                denoise=dip_denoise,
                contrast=dip_contrast,
                sharpen=dip_sharpen,
                strength=dip_strength,
                brightness=dip_brightness,
                brightness_direction=brightness_direction,
                noise_type=noise_type,
                canny_low=canny_low,
                canny_high=canny_high,
                denoise_strength=ds, brightness_strength=bs, contrast_strength=cs,
                sharpen_strength=ss, sharpen_radius=radius, detail_threshold=detail,
                adaptive_canny=adaptive_canny, extra_enhance=extra_enhance
            )
        )

except Exception as exc:

    st.error(f"Image preprocessing failed: {exc}")

    st.stop()


# ==================================================
# Original and enhanced images
# ==================================================

st.header("Image Enhancement Results")

left, right = st.columns(2)

with left:

    st.subheader("Original Image")
    display_image(original_bgr)

with right:

    st.subheader("Enhanced Image")
    display_image(enhanced_bgr)


# ==================================================
# DIP analysis
# ==================================================

if show_preprocessing:

    st.divider()

    st.header("Digital Image Processing Analysis")

    st.info(
        f'Estimated / selected noise type: '
        f'{dip_report["noise_type"].upper()}'
    )

    st.caption(
        "Automatic noise identification is heuristic "
        "and may misclassify real image noise."
    )

    st.write(
        "**Applied operations:**",
        ", ".join(dip_report["applied"]) or "None"
    )

    # ==========================================
    # Image quality metrics
    # ==========================================

    st.subheader("Image Quality Metrics")

    metrics = pd.DataFrame({
        "Before": dip_report["before"],
        "After": dip_report["after"]
    })

    metrics["Difference"] = (
        metrics["After"] - metrics["Before"]
    )

    st.dataframe(
        metrics.round(3),
        use_container_width=True
    )

    st.caption(
        "Noise and sharpness measurements are estimates. "
        "Higher values do not always indicate better quality."
    )

    # ==========================================
    # Individual techniques
    # ==========================================

    st.subheader("Individual DIP Techniques")

    for stage_name, stage in stages.items():

        with st.expander(
            stage_name,
            expanded=True
        ):

            before = stage["before"]
            after = stage["after"]

            display_comparison(before, after)

            if show_stage_histograms:

                st.markdown(
                    "**Before & After Histogram**"
                )

                display_histograms(before, after)

    # ==========================================
    # Overall histogram
    # ==========================================

    st.subheader("Overall Histogram Comparison")

    display_histograms(
        original_bgr,
        enhanced_bgr
    )

    # ==========================================
    # Edge detection
    # ==========================================

    st.subheader("Canny Edge Detection")

    actual_low, actual_high = dip_report.get("canny_thresholds", (canny_low,canny_high))
    st.caption(f"Canny thresholds: {actual_low}, {actual_high}")
    original_edges = detect_edges(original_bgr, actual_low, actual_high)

    display_comparison(
        original_edges,
        edges
    )

    d1, d2 = st.columns(2)

    with d1:

        download_image(
            "Download Enhanced Image",
            enhanced_bgr,
            "enhanced_image.png"
        )

    with d2:

        download_image(
            "Download Edge Map",
            edges,
            "canny_edges.png"
        )


# ==================================================
# Run AI analysis
# ==================================================

st.divider()

if st.button("🔍 Analyze Image", type="primary"):

    road_result = None
    scaled_depth = None
    heat = None
    lane_mask = None
    lane_overlay = None

    tabs = st.tabs(["Obstacles", "Road damage", "Depth", "Lanes", "Comparison", "Combined"] )
    with tabs[0]:
        # ==========================================
        # Model 1: Obstacle Detection
        # ==========================================

        try:

            with st.spinner("Running obstacle detection..."):

                detector = load_yolo(YOLO_PATH)

                detection_input = (
                    original_bgr
                    if yolo_input == "original"
                    else enhanced_bgr
                )

                result = run_obstacles(detector, detection_input)

                annotated_bgr = result.plot(
                    labels=show_labels,
                    line_width=2,
                    font_size=10,
                    conf=show_conf
                )

        except Exception as exc:

            st.error(f"Obstacle detection failed: {exc}")

            st.stop()

        st.header("Obstacle Detection")

        display_image(annotated_bgr)

        obstacle_records = extract_detections(
            result,
            "Obstacle YOLO"
        )

        for idx, row in enumerate(obstacle_records):
            row["Object"] = idx + 1

        st.metric(
            "Obstacle Detections",
            len(obstacle_records)
        )

        if obstacle_records:

            st.warning(
                f"{len(obstacle_records)} potential "
                "obstacle(s) detected."
            )

            st.dataframe(
                pd.DataFrame(obstacle_records)[
                    ["Object", "Class", "Confidence"]
                ],
                hide_index=True,
                use_container_width=True
            )

        else:

            st.info(
                "No obstacles detected above the threshold. "
                "Undetected obstacles may still exist."
            )

    with tabs[1]:
        # ==========================================
        # Model 2: Road Damage Detection
        # ==========================================

        if use_road:

            try:

                with st.spinner("Detecting road damage..."):

                    road_detector = load_road_model(
                        ROAD_PATH
                    )

                    road_result = road_detector.predict(
                        source=original_bgr if road_input == "original" else enhanced_bgr,
                        conf=road_confidence,
                        verbose=False
                    )[0]

                    road_annotated = road_result.plot(
                        labels=show_labels,
                        conf=show_conf
                    )

                st.divider()

                st.header("Road Damage Detection")

                display_image(road_annotated)

                road_records = extract_detections(
                    road_result,
                    "Road Damage YOLO"
                )

                st.metric(
                    "Road Damage Detections",
                    len(road_records)
                )

                if road_records:

                    st.warning(
                        f"{len(road_records)} potential "
                        "road damage region(s) detected."
                    )

                    st.dataframe(
                        pd.DataFrame(road_records)[
                            ["Class", "Confidence"]
                        ],
                        hide_index=True,
                        use_container_width=True
                    )

                else:

                    st.info(
                        "No road damage detected above the "
                        "threshold. Damage may still be present."
                    )

            except Exception as exc:

                road_result = None

                st.error(
                    f"Road damage detection failed: {exc}"
                )

    with tabs[2]:
        # ==========================================
        # Model 3: Depth Anything V2
        # ==========================================

        if use_depth:

            try:

                with st.spinner("Estimating relative depth..."):

                    scaled_depth, heat = estimate_depth(
                        original,
                        original_rgb
                    )

                st.divider()

                st.header("Relative Depth Estimation")

                col1, col2 = st.columns(2)

                with col1:

                    st.subheader("Original Image")

                    display_image(original_bgr)

                with col2:

                    st.subheader("Depth Map")

                    display_image(heat)

                st.caption(
                    "Warmer heatmap regions indicate "
                    "relatively closer regions. These values "
                    "are not distances in meters."
                )

                st.caption(f"Score scale: {depth_scale} | Medium >= {depth_medium:.2f} | Near >= {depth_near:.2f}")
                st.write("Scene score percentiles:", dict(zip(["10%", "50%", "90%"], np.round(np.percentile(scaled_depth, [10, 50, 90]), 3).tolist())))
                if obstacle_records:

                    scores = calculate_relative_depth(
                        obstacle_records,
                        scaled_depth
                    )

                    st.dataframe(
                        pd.DataFrame(scores)[
                            [
                                "Object",
                                "Class",
                                "Relative depth score",
                                "Proximity"
                            ]
                        ],
                        hide_index=True,
                        use_container_width=True
                    )

            except Exception as exc:

                scaled_depth = None
                heat = None

                st.error(
                    f"Depth estimation failed: {exc}"
                )

    with tabs[3]:
        # ==========================================
        # Model 4: Lane Detection
        # ==========================================
        if use_lane:
            try:
                with st.spinner("Segmenting lane markings..."):
                    lane_mask, lane_input_shape, lane_output_shape = predict_lane_mask(
                        original_bgr, lane_threshold, lane_normalization, int(lane_class)
                    )
                    raw_lane_mask = lane_mask.copy()
                    if lane_cleanup:
                        lane_mask = clean_lane_mask(lane_mask)
                    lane_overlay = overlay_lanes(original_bgr, lane_mask)
                st.divider()
                st.header("Lane Detection — U-Net")
                a, b, c = st.columns(3)
                with a:
                    st.subheader("Original Image")
                    display_image(original_bgr)
                with b:
                    st.subheader("Segmentation Mask")
                    display_image(lane_mask)
                with c:
                    st.subheader("Lane Overlay")
                    display_image(lane_overlay)
                with st.expander("Raw vs cleaned lane mask"):
                    display_comparison(raw_lane_mask, lane_mask)
                st.metric("Predicted lane pixel coverage", f"{100 * np.mean(lane_mask > 0):.2f}%")
                st.caption(f"Input: {lane_input_shape} | Output: {lane_output_shape}")
                st.caption("Green marks predicted lane pixels only, not a safe lane or driving instruction. Lane departure status: Unknown (single image).")
                if not np.any(lane_mask):
                    st.info("No lane pixels predicted at the selected settings.")
            except Exception as exc:
                lane_mask = None
                lane_overlay = None
                st.error(f"Lane detection failed: {exc}")

    with tabs[4]:
        if compare_inputs:
            with st.expander("Original vs enhanced model comparison", expanded=True):
                for name, runner in [("Obstacle", lambda im: run_obstacles(detector, im))] + ([("Road damage", lambda im: load_road_model(ROAD_PATH).predict(source=im, conf=road_confidence, verbose=False)[0])] if use_road else []):
                    try:
                        a, b = runner(original_bgr), runner(enhanced_bgr)
                        st.subheader(name)
                        display_comparison(a.plot(font_size=10, line_width=2), b.plot(font_size=10, line_width=2))
                        st.write(f"Original: {len(a.boxes)} | Enhanced: {len(b.boxes)} detections")
                    except Exception as exc:
                        st.warning(f"Comparison failed: {exc}")
                st.caption("Detection counts do not measure accuracy without ground truth.")

    with tabs[5]:
        # ==========================================
        # Combined analysis
        # ==========================================

        st.divider()

        st.header("Combined AI Analysis")

        combined_bgr, combined_records = combine_models(
            lane_overlay if lane_overlay is not None else original_bgr,
            result,
            road_result,
            scaled_depth,
            show_labels,
            show_conf
        )

        display_image(combined_bgr)

        st.caption(
            "🟢 Green boxes: Obstacles | "
            "🔴 Red boxes: Road Damage | Green lane pixels: U-Net segmentation (if enabled)"
        )

        obstacle_count = sum(
            row["Model"] == "Obstacle YOLO"
            for row in combined_records
        )

        road_count = sum(
            row["Model"] == "Road Damage YOLO"
            for row in combined_records
        )

        near_count = sum(
            row["Proximity"] == "Near"
            for row in combined_records
        )

        m1, m2, m3, m4 = st.columns(4)

        m1.metric(
            "Total Detections",
            len(combined_records)
        )

        m2.metric(
            "Obstacles",
            obstacle_count
        )

        m3.metric(
            "Road Damage",
            road_count if road_result is not None else "N/A"
        )

        m4.metric(
            "Estimated Nearby Regions",
            near_count if scaled_depth is not None else "N/A"
        )

        # ==========================================
        # Combined report
        # ==========================================

        if combined_records:

            combined_df = pd.DataFrame(
                combined_records
            )

            st.subheader("Combined Detection Report")

            st.dataframe(
                combined_df[
                    [
                        "Object",
                        "Model",
                        "Class",
                        "Confidence",
                        "Relative depth score",
                        "Proximity"
                    ]
                ],
                hide_index=True,
                use_container_width=True
            )

            st.caption(
                "Proximity categories are experimental "
                "and normalized within the current image. "
                "They are not validated safety indicators."
            )

            # ======================================
            # Potential hazard notifications
            # ======================================

            st.subheader(
                "Potential Hazard Notifications"
            )

            notification_count = 0

            for row in combined_records:

                if row["Model"] == "Road Damage YOLO":

                    st.warning(
                        f'Potential road damage: '
                        f'{row["Class"]} | '
                        f'Proximity: {row["Proximity"]}'
                    )

                    notification_count += 1

                elif row["Proximity"] == "Near":

                    st.warning(
                        f'Potential nearby obstacle: '
                        f'{row["Class"]}'
                    )

                    notification_count += 1

            if notification_count == 0:

                st.info(
                    "No notifications triggered by the "
                    "experimental rules. This does not "
                    "establish that the area is safe."
                )

            st.download_button(
                "Download Combined Report (CSV)",
                data=combined_df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="safestep_report.csv",
                mime="text/csv",
                on_click="ignore"
            )

        else:

            st.info(
                "No detections above the selected thresholds. "
                "Hazards may still be present."
            )

        # ==========================================
        # Download results
        # ==========================================

        st.subheader("Download Results")

        d1, d2 = st.columns(2)

        with d1:

            download_image(
                "Download Annotated Image",
                annotated_bgr,
                "safestep_detection.png"
            )

        with d2:

            download_image(
                "Download Combined Detection Image",
                combined_bgr,
                "safestep_combined.png"
            )

        if lane_overlay is not None:
            download_image("Download Lane Overlay", lane_overlay, "safestep_lanes.png")
            download_image("Download Lane Mask", lane_mask, "safestep_lane_mask.png")

        if heat is not None:

            download_image(
                "Download Depth Map",
                heat,
                "safestep_depth.png"
            )

        if road_result is not None:

            download_image(
                "Download Road Damage Image",
                road_result.plot(
                    labels=show_labels,
                    line_width=2,
                    font_size=10,
                    conf=show_conf
                ),
                "safestep_road_damage.png"
            )

        st.divider()

        st.caption(
            "SafeStep AI | Digital Image Processing "
            "& Computer Vision"
        )