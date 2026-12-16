# SafeStep AI

A sidewalk and road scene analyser built as a Digital Image Processing course project. You upload a photo (or take one with the camera), and the app runs classical image-processing enhancement alongside four trained models: obstacle detection, road-damage detection, relative depth estimation and lane segmentation.

![SafeStep AI architecture](docs/architecture.png)

> **Academic research prototype.** Detections, depth estimates and enhanced images are experimental. Do not rely on this application for safe navigation.

## What the app does

The Streamlit interface (`app.py`) is one page with four parts:

1. **DIP Enhancement Lab** — the image-processing section. Choose `auto`, `manual` or `off`, set a global strength, and in manual mode pick a denoising filter, a brightness method, a contrast method and a sharpening method, each with its own strength. Canny thresholds can be fixed or adaptive. The app then shows the original and enhanced image side by side, per-stage before/after comparisons, per-stage histograms, a before/after metrics table and both edge maps.
2. **Scene analysis** — four models, each in its own tab: obstacle detection, road damage, relative depth and lane segmentation.
3. **Comparison and combined views** — the model outputs shown over the same image.
4. **Model status** — which model files were found at startup.

## Pipeline

```
image  ->  preprocessing.enhance_image()  ->  enhanced image + edge map
                                              |
                    +-------------------------+-------------------------+
                    |             |            |           |            |
                obstacle       road damage   relative     lane      combined
                 YOLO            YOLO        depth       U-Net      analysis
              (best.pt)    (road_damage.pt) (DA V2)  (lane_detection.keras)
```

The preprocessing stage is independent of the models: the analysis tabs can run on either the original or the enhanced image (there is a `YOLO input` selector), which is what makes the DIP part measurable rather than decorative.

## The preprocessing module

`preprocessing/preprocess.py` is the whole image-processing toolbox. Everything luminance-related runs on the **L channel of CIE Lab**, so hue and saturation are not dragged around, and all arithmetic is done in `float32` with a soft knee at the ends instead of hard clipping.

### `enhance_image(...)`

The single entry point used by the app. It returns `(enhanced_bgr, edges, stages, dip_report)`.

* `stages` is an ordered dict of `{name: {"before": ..., "after": ...}}`, which is what the per-stage expanders display.
* `dip_report` holds the before/after metrics, the list of applied operations, the detected noise type and the Canny thresholds actually used.

`mode="off"` returns the image untouched. `mode="manual"` applies exactly the operations you selected, in the order denoise → brightness → contrast → sharpen. `mode="auto"` ignores the manual selections and decides for itself.

### Auto mode

Auto mode measures the image first (`analyse_image`): exposure, dynamic range, shadow and highlight clipping, haze, colour cast, noise floor, relative acutance and saturation. It then offers each correction to a no-reference quality score and keeps it **only if the score improves**:

| Problem found | Correction |
| --- | --- |
| Impulse (salt and pepper) noise | adaptive median that only touches flagged, isolated pixels |
| Sensor grain | non-local means, or bilateral on large frames, with strength from the measured noise floor |
| Colour cast | grey-world white balance computed on near-neutral pixels, luminance held constant |
| Haze | dark-channel-prior dehazing with a smoothed transmission map |
| Wrong exposure | gamma correction toward a target mid-tone, with the top end protected |
| Low contrast | CLAHE (or percentile stretch) on L, amount from the measured dynamic-range deficit |
| Soft detail | noise-aware unsharp mask, skipped when the noise floor is too high to sharpen safely |

The tone steps are generated at three strengths and the best one is selected by the same score, so a clean photo is left almost untouched while a dark, hazy or washed-out one is corrected. The decisions and their scores are returned in `dip_report["auto_plan"]`, so nothing is hidden.

### Manual operations

| Control | Function | What it does |
| --- | --- | --- |
| Denoising | `median_filter`, `weighted_mean_filter`, `gaussian_filter`, `lee_filter`, `kuan_filter`, `frost_filter`, `bilateral_filter`, `nlmeans_filter` | median caps at 5×5 and iterates instead of a destructive 7×7; Gaussian kernel now follows its sigma; Lee/Kuan/Frost estimate the noise coefficient of variation from the image instead of from the slider |
| Brightness | `enhance_brightness` | additive, multiplicative and gamma, increase or decrease, on L only, with a soft highlight rolloff or shadow toe |
| Contrast | `enhance_contrast` | equalisation (histogram-clipped), percentile stretch, CLAHE, multiplicative around the image's own mid-tone |
| Sharpening | `sharpen_image` | unsharp, Laplacian, high-boost; detail below the measured noise floor is not amplified, overshoot is limited, mean brightness is preserved |
| Edges | `detect_edges` | Canny with `L2gradient`, thresholds clamped to valid range |
| Metrics | `image_metrics`, `calculate_histogram` | brightness, contrast, Laplacian sharpness, estimated noise, entropy |

`denoise_image`, `estimate_noise_type`, `impulse_mask`, `adaptive_impulse_filter`, `local_statistics`, `save_stage` and `to_uint8` remain public helpers.

## Model assets

All weights are stored in the repository, so the app runs offline once the environment is installed.

| File | Used by | Notes |
| --- | --- | --- |
| `models/best.pt` | Obstacle detection | Ultralytics YOLO, ~20 MB |
| `models/road_damage.pt` | Road damage detection | Ultralytics YOLO, ~24 MB |
| `models/depth_anything_v2/` | Relative depth | Depth Anything V2 (DINOv2 ViT-S backbone), 518×518 input, loaded with `transformers` in local-files-only mode |
| `models/lane_detection.keras` | Lane segmentation | Keras 3 encoder-decoder U-Net, single-channel mask output, ~119 MB |
| `models/instructir/` | not loaded by the app | image-restoration weights kept with the project; no code path uses them yet |

`models/lane_detection.keras` is tracked with Git LFS. If you clone without `git-lfs`, that file is a ~130-byte pointer and the lane model will fail to load.

## Install and run

```bash
# Git LFS is required for the lane model
git lfs install
git clone https://github.com/youssefeldawey0/SafeStep-AI.git
cd SafeStep-AI
git lfs pull

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install streamlit opencv-python numpy pandas pillow \
            ultralytics torch torchvision transformers keras tensorflow
```

Python 3.10 or newer. The lane model is a Keras 3 file (`keras.saving.load_model`), so it needs Keras 3 with a working backend; TensorFlow is the simplest choice, and PyTorch is installed anyway for the depth model. On a machine without CUDA everything still runs on CPU, just slowly — the depth and lane models are the slow parts.

```bash
streamlit run app.py
```

Then open the URL Streamlit prints, upload a sidewalk or road photo, and use the DIP Enhancement Lab before pressing **Analyze Image**.

## Repository layout

```
app.py                        Streamlit application (UI, models, tabs)
preprocessing/preprocess.py   image-processing toolbox and the auto pipeline
models/                       model weights (see table above)
docs/architecture.png         architecture diagram used above
lane detection.ipynb          lane U-Net training experiments
test model2.ipynb             model experiments
Untitled2.ipynb               scratch experiments
```

## Limitations

* The models were trained on small, course-scale datasets. Obstacle and road-damage detections are frequently wrong, especially in poor light, rain or heavy shadows.
* Depth is **relative**, not metric: it orders pixels within one image and says nothing about distance in metres.
* Lane masks are trained on marked road lanes; on brick sidewalks, gravel or unmarked paths the output is not meaningful.
* The auto enhancer optimises a no-reference proxy, not human preference. It deliberately leaves images it cannot measurably improve alone.
* Nothing here is a navigation aid. It is a teaching project about image processing and small-model inference.
