# Implementation and Architecture

This document describes how the drone CV pipeline is structured and what each module owns. It is intended for engineering, GIS, analytics, and public health teams that need to understand or integrate the pipeline.

## High-Level Workflow

`main.py` is the pipeline entrypoint. It parses CLI arguments, resolves the input video, prepares directories, cleans generated artifacts for the selected run, extracts frames, runs feature detection, writes outputs, and optionally evaluates ROC/AUC performance.

The default execution flow is:

1. `pipeline/frame_extractor.py` samples frames from the input video.
2. `pipeline/feature_runner.py` runs all frame-level detectors.
3. `utils/visualizer.py` optionally writes annotated frame images.
4. `utils/heatmap_generator.py` and `pipeline/heatmap_converter.py` optionally write pixel and block heatmaps.
5. `pipeline/derived_features.py` optionally creates spatial grid features.
6. `utils/geojson_exporter.py` optionally converts grid cells to GeoJSON polygons.
7. `pipeline/roc_evaluator.py` optionally generates ROC curves and AUC summaries.

## Main Orchestration

### `main.py`

Responsibilities:

- Accepts `--video`, `--step`, `--fast`, and `--no-*` flags.
- Defaults to the first supported video in `data/raw_videos/` when `--video` is not provided.
- Creates required directories under `data/` and `outputs/`.
- Removes stale generated artifacts from selected frame, visual, heatmap, GeoJSON, and grid JSON directories before each run.
- Calls `extract_frames`, `run_feature_pipeline`, and `evaluate_pipeline_performance`.
- Creates pseudo-ground-truth when a matching ground truth CSV is not present.

## Frame Extraction

### `pipeline/frame_extractor.py::extract_frames`

Inputs:

- `video_path`: Input video file.
- `out_dir`: Output directory for sampled frames.
- `step`: Save every Nth frame.

Output:

- Sequential JPEG files named `frame_0000.jpg`, `frame_0001.jpg`, and so on in `data/frames/<video_name>/`.

## Detection Layer

### Water Detection: `models/water_detector.py`

Purpose:

- Detect standing water that may support mosquito breeding.

Runtime behavior:

- Uses `models/water_rf.pkl` when present.
- Falls back to `models/water_unet.pth` when the Random Forest model is missing.
- Returns `0.0` and an empty mask if neither model is available.

Random Forest features:

- HSV hue, saturation, and value.
- Laplacian texture response.
- Grayscale intensity as a reflection proxy.

Outputs:

- `water` score between `0.0` and `1.0`.
- Binary water mask used by heatmaps and derived spatial features.

### Vegetation Detection: `models/vegetation_detector.py`

Purpose:

- Detect vegetation cover that can indicate shaded, humid microclimates.

Implementation:

- Builds an HSV green-range mask.
- Applies Laplacian texture gating to keep rough leaf-like regions and reduce smooth green false positives.

Outputs:

- `vegetation` score between `0.0` and `1.0`.
- Binary vegetation mask.

### Shadow Detection: `models/shadow_detector.py`

Purpose:

- Detect dark areas where standing water may evaporate more slowly.

Implementation:

- Converts each frame to grayscale.
- Marks pixels darker than `60%` of the frame's average brightness.

Outputs:

- `shadow` score between `0.0` and `1.0`.
- Binary shadow mask.

### Breeding-Object Detection: `utils/yolo_helper.py`

Purpose:

- Identify object categories that can act as container-like breeding habitats.

Implementation:

- Uses local YOLOv8 inference from `yolov8n.pt`.
- Maps supported COCO labels such as `bottle`, `cup`, `bowl`, `potted plant`, `vase`, and `trash can` into breeding-risk categories.
- A custom `models/yolo_containers.pt` loader exists, but the current `get_breeding_object_summary` path uses the shared YOLO label model.

Outputs:

- `breeding_possible`: `1` when mapped breeding-risk objects are detected, otherwise `0`.
- `breeding_objects`: comma-separated risk category labels, or `None`.
- Bounding boxes used for container-mask features and optional visualization.

## Feature Runner

### `pipeline/feature_runner.py::run_feature_pipeline`

Responsibilities:

- Iterates through extracted `.jpg` frames.
- Runs the water, vegetation, shadow, and breeding-object detectors.
- Writes consolidated frame scores to `outputs/scores.csv`.
- Optionally writes visual overlays, heatmaps, block heatmaps, grid JSON, and GeoJSON files.

Score columns currently written:

- `frame`
- `water`
- `vegetation`
- `shadow`
- `breeding_possible`
- `breeding_objects`

## Derived Spatial Features

### `pipeline/derived_features.py`

Derived features convert pixel-level masks into grid-level indicators that are easier to consume in GIS and analytics workflows.

Key functions:

| Function | Purpose |
| --- | --- |
| `compute_water_proximity` | Calculates normalized proximity to detected water using a distance transform. |
| `compute_vegetation_density` | Smooths the vegetation mask to represent local vegetation density. |
| `_compute_low_motion_proxy` | Estimates low-texture areas as a proxy for stagnant surfaces. |
| `compute_stagnant_water` | Combines water, low-motion proxy, vegetation, and shadow weights into a stagnant-water likelihood map. |
| `aggregate_to_grid` | Aggregates pixel-level features into fixed grid cells. |

Configuration is loaded from `config/derived_features.yaml`:

```yaml
grid_size: 16
vegetation_blur_kernel: 21
weights:
  water_presence: 0.5
  low_motion_proxy: 0.2
  vegetation_nearby: 0.2
  shadow_presence: 0.1
```

## GeoJSON Export

### `utils/geojson_exporter.py`

Responsibilities:

- Converts each grid cell into a GeoJSON polygon.
- Stores frame ID, timestamp, cell ID, and feature scores as properties.
- Uses pseudo longitude/latitude coordinates derived from pixel positions when real geospatial metadata is not supplied.

Integration note:

- Downstream GIS teams should treat current GeoJSON coordinates as image-relative placeholders unless a real georeferencing step is added.

## Evaluation

### `pipeline/roc_evaluator.py::evaluate_pipeline_performance`

Responsibilities:

- Merges `outputs/scores.csv` with a matching ground truth CSV on `frame`.
- Evaluates `water`, `vegetation`, and `shadow` against `<feature>_gt` columns.
- Writes `outputs/roc_curves/combined_roc_panel.png`.
- Writes `outputs/roc_curves/roc_summary.csv`.

If AUC is below `0.5`, the evaluator inverts the score direction for reporting. This helps identify and compensate for flipped labels during evaluation without changing the original input files.

## Team Integration Notes

- Use `outputs/scores.csv` for frame-level analytics.
- Use `outputs/grid_features/*.json` for image-grid analytics.
- Use `outputs/geojson/*.geojson` for GIS ingestion, with the coordinate caveat above.
- Use `outputs/visuals/` and heatmaps for QA and stakeholder review.
- Use real ground truth CSVs for meaningful ROC/AUC results; pseudo-ground-truth is only a fallback to keep the pipeline runnable.
