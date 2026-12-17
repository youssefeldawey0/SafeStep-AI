# SafeStep AI

A road and sidewalk scene analyser built as a Digital Image Processing course project. You upload a photo (or take one with the camera), the app enhances it with classical image processing, and then four models run over the image: obstacle detection, road damage detection, relative depth estimation and lane segmentation. Everything runs locally in a Streamlit app, and the weights ship with the repo.

> **Academic research prototype.** Detections, depth estimates and enhanced images are experimental. Do not use this application for navigation or as a safety aid.

## Results

Obstacle model, test split (1,500 images, 4,112 labelled instances, `imgsz=832`):

| Metric | Value |
| --- | --- |
| Precision | 0.671 |
| Recall | 0.591 |
| mAP50 | 0.652 |
| mAP50-95 | 0.456 |

Per class:

| Class | Images | Instances | P | R | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- | --- | --- |
| static_obstacle | 742 | 1,831 | 0.800 | 0.628 | 0.759 | 0.556 |
| vehicle_hazard | 467 | 952 | 0.724 | 0.659 | 0.745 | 0.562 |
| person | 212 | 615 | 0.585 | 0.345 | 0.432 | 0.252 |
| bench | 113 | 208 | 0.749 | 0.577 | 0.681 | 0.430 |
| curb | 54 | 180 | 0.522 | 0.450 | 0.459 | 0.318 |
| stairs | 101 | 123 | 0.728 | 0.463 | 0.550 | 0.353 |
| dog | 78 | 108 | 0.720 | 0.857 | 0.860 | 0.675 |
| bus_stop | 47 | 50 | 0.564 | 0.648 | 0.669 | 0.496 |
| cane | 22 | 45 | 0.642 | 0.689 | 0.711 | 0.467 |

Where it is weak: `person` (mAP50 0.432, recall 0.345) is the hardest class, mostly people at distance or in shadow. `static_obstacle` and `vehicle_hazard` carry most of the labels and score best. `cane` has only 45 test instances, so its numbers are noisy.

## Pipeline

```mermaid
flowchart LR
    A[Input image<br/>upload or camera] --> B[DIP enhancement<br/>preprocessing/preprocess.py]
    B --> C[Analyze Image]
    C --> D[Obstacle detection<br/>YOLO26s, best.pt]
    C --> E[Road damage<br/>YOLOv8, road_damage.pt]
    C --> F[Relative depth<br/>Depth Anything V2 Small]
    C --> G[Lane mask<br/>Keras U-Net]
    D --> H[Comparison and combined report]
    E --> H
    F --> H
    G --> H
```

The enhancement stage is independent of the models. Both the obstacle and road-damage tabs can run on either the original or the enhanced image, so the effect of the image processing is visible instead of assumed.

## What the app does

One page, four parts.

1. **DIP Enhancement Lab** (sidebar). Mode `auto`, `manual` or `off`, plus a global strength. In manual mode you pick a denoise filter, a brightness method, a contrast method and a sharpening method, each with its own strength. Canny thresholds can be fixed or adaptive.
2. **Enhancement results and analysis**. Original and enhanced image side by side, per-technique before/after comparisons, per-stage histograms, a before/after metrics table and both edge maps.
3. **Scene analysis**, six tabs: Obstacles, Road damage, Depth, Lanes, Comparison, Combined.
4. **Model status**. Which weight files were found at startup.

Details worth knowing:

* Obstacle detections use a per-class confidence floor, because the nine classes are not equally reliable.
* The depth tab turns the depth map into a scene percentile score, then reports a relative depth score and a Near/Medium/Far proximity label for every detected obstacle box. These are normalised within the current image and are not distances in metres.
* The combined tab joins detections from every model into one report, raises experimental hazard notifications, and exports the table as CSV. Annotated images and lane overlays can be downloaded.

## Training

The obstacle model is the only model trained for this project.

| | |
| --- | --- |
| Base model | `yolo26s.pt` (COCO pretrained) |
| Dataset | Roboflow Universe `sod-enect-cfjjc`, version 2 |
| Split | 14,000 train / 1,500 valid / 1,500 test images |
| Classes | 9: person, vehicle_hazard, static_obstacle, curb, dog, stairs, cane, bench, bus_stop |
| Settings | 50 epochs, `imgsz=832`, `batch=8`, SGD, `lr0=0.001`, `patience=10` |
| Hardware | single Colab GPU |

The training images were preprocessed before training, not fed raw: Gaussian blur, +15 brightness, contrast stretch on the L channel of CIE Lab, and a 5x5 sharpen kernel. The Canny edge maps were saved next to the images as a separate output. That is why the app's `YOLO input` selector defaults to the enhanced image, since it is the closer match to what the model saw during training.

`Untitled2.ipynb` holds the dataset preparation, the training run and the test evaluation.

## The preprocessing module

`preprocessing/preprocess.py` is the module the app actually imports. All luminance work happens on the L channel of CIE Lab, so hue and saturation are left alone.

`enhance_image(...)` is the single entry point. It returns `(enhanced_bgr, edges, stages, dip_report)`:

* `stages` is an ordered dict of `{name: {"before": ..., "after": ...}}`, which drives the per-stage comparisons and histograms.
* `dip_report` holds the before/after metrics, the list of operations applied, the detected noise type and the Canny thresholds used.

`mode="off"` returns the image untouched. `mode="manual"` applies exactly what you selected, in the order denoise, brightness, contrast, sharpen. `mode="auto"` ignores the manual selections and decides from measured image statistics:

| Measurement | Decision |
| --- | --- |
| Estimated noise type | impulse uses an adaptive median that only touches flagged pixels; gaussian uses non-local means; speckle uses the Lee filter; below a noise floor of about 2 nothing is denoised |
| Median grey level below 100 or above 195 | gamma correction up or down, with strength scaled by the distance from mid grey |
| 95th minus 5th percentile below 110 | CLAHE (or a percentile stretch) on L |
| Sharpness below 250, noise below 7, contrast above 8 | noise-aware unsharp mask, with the detail threshold raised to the measured noise |
| Always, in auto mode | adaptive Canny thresholds from the 90th percentile of the Sobel magnitude |

Manual operations:

| Control | Functions |
| --- | --- |
| Denoising | `median_filter`, `weighted_mean_filter`, `gaussian_filter`, `lee_filter`, `kuan_filter`, `frost_filter`, `bilateral_filter`, `nlmeans_filter` |
| Brightness | `enhance_brightness` with additive, multiplicative or gamma, increase or decrease |
| Contrast | `enhance_contrast` with equalize, percentile stretch, CLAHE or multiplicative around the mid tone |
| Sharpening | `sharpen_image` with unsharp, Laplacian or high boost |
| Edges | `detect_edges`, Canny with `L2gradient` and clamped thresholds |
| Metrics | `image_metrics`, `calculate_histogram`, `calculate_entropy` |

**Note on the duplicate file.** `app.py` imports `preprocessing/preprocess.py`. The `preprocess.py` in the repo root is a longer standalone version of the same toolbox that adds dark-channel dehazing, grey-world white balance and a no-reference quality score used to accept or reject each correction. Nothing imports it today, so it is a prototype, not part of the running app.

## Model assets

| File | Used by | Source | Licence |
| --- | --- | --- | --- |
| `models/best.pt` (~20 MB) | Obstacle detection | trained for this project, YOLO26s, 9 classes | mine |
| `models/road_damage.pt` (~24 MB) | Road damage: alligator, crack, pothole | `nsr51324/Road_Damage_Object_Detection` on Hugging Face, YOLOv8 | MIT |
| `models/depth_anything_v2/` (~99 MB) | Relative depth | `depth-anything/Depth-Anything-V2-Small-hf`, loaded offline with `transformers` | Apache-2.0 |
| `models/lane_detection.keras` (~119 MB) | Lane segmentation | `Tilak1812/lane-detection-unet-tusimple`, Keras U-Net trained on TuSimple | none declared |
| `models/instructir/` (~64 MB) | not loaded by the app | InstructIR, ECCV 2024 | MIT |

`models/lane_detection.keras` is tracked with Git LFS. A clone without `git lfs` gets a 134 byte pointer file and the lane tab will fail to load.

## Install and run

Python 3.11 or newer (3.11 or 3.12 are the safest choices, the pinned `streamlit`, `numpy` and `keras` releases all require 3.11 or later).

```bash
git lfs install
git clone https://github.com/youssefeldawey0/SafeStep-AI.git
cd SafeStep-AI
git lfs pull

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Then open the URL Streamlit prints, load a photo, play with the DIP lab, and press **Analyze Image**.

The lane model is a Keras 3 file loaded with `keras.saving.load_model(..., compile=False)`, so it needs a working Keras backend. TensorFlow is the simplest choice and is already in the requirements.

Everything runs on CPU if there is no CUDA device, just slowly. Depth and lane segmentation are the slow parts. `requirements.txt` installs the default PyTorch build; if you want the smaller CPU-only wheels, install those two packages first with `--index-url https://download.pytorch.org/whl/cpu`.

## Repository layout

```
app.py                       Streamlit app: UI, model loading, tabs, reports
preprocessing/preprocess.py  image processing toolbox used by the app
preprocess.py                longer standalone version of the same toolbox, not imported
models/                      weights (see the table above)
Untitled2.ipynb              dataset prep, training and test evaluation for the obstacle model
lane detection.ipynb         downloading and converting the lane U-Net to .keras
test model2.ipynb            scratch notebook for the road damage model
requirements.txt             pinned runtime dependencies
```

## Limitations

* The obstacle model was trained on a course-scale dataset. Detections are frequently wrong in poor light, rain, motion blur and heavy shadow, and `person` is the weakest class.
* The road damage model is third party and was trained on road surfaces, not sidewalks. Its three classes are alligator, crack and pothole.
* Depth is relative, not metric. It orders pixels inside one image and says nothing about distance in metres.
* Lane masks come from a model trained on marked highway lanes. On brick sidewalks, gravel or unmarked paths the output is not meaningful.
* Auto mode is a fixed set of thresholds on measured statistics, not a learned or perceptual quality model. It can leave a hazy or badly exposed image untouched when the measurements do not cross those thresholds.
* Nothing here is a navigation aid.

## Licence

There is no licence file in the repo yet. If one is added, it should cover the application code only: the bundled third-party weights stay under their own terms, as listed in the model table, and the lane U-Net has no licence declared by its author, so it should be credited and not redistributed under a new licence.

## Next steps

* Add screenshots and a short demo GIF to this README (the app is much easier to judge from a picture than from a description).
* Deploy a public demo (Hugging Face Spaces or Streamlit Community Cloud) and link it here.
* Decide what to do with the root `preprocess.py`: wire its dehazing and quality score into `preprocessing/preprocess.py`, or delete it.
