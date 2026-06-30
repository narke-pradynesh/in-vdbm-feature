# Inputs and Outputs

This document defines the data contracts for teams providing input data to the drone CV pipeline or consuming its outputs.

## Required Input

### Raw Drone Video

| Field | Requirement |
| --- | --- |
| Directory | `data/raw_videos/` |
| Supported formats | `.mp4`, `.avi`, `.mov`, `.mkv` |
| CLI usage | `python main.py --video data/raw_videos/sample.mp4` |

If `--video` is omitted, `main.py` uses the first supported video found in `data/raw_videos/`, sorted by filename.

## Optional Input

### Ground Truth CSV

Ground truth is only required for meaningful ROC/AUC evaluation. If it is missing, the pipeline creates pseudo-ground-truth from score medians so the run can finish, but those fallback metrics should not be used for model validation.

| Field | Requirement |
| --- | --- |
| Directory | `data/ground_truth/` |
| Naming | `<video_name>_gt.csv` |
| Example | `sample_gt.csv` for `sample.mp4` |
| Join key | `frame` |

Required columns:

```csv
frame,water_gt,vegetation_gt,shadow_gt
frame_0000.jpg,1,0,1
frame_0001.jpg,0,1,0
```

Column meanings:

| Column | Meaning |
| --- | --- |
| `frame` | Extracted frame filename. Must match the names in `outputs/scores.csv`. |
| `water_gt` | Binary label for water presence. |
| `vegetation_gt` | Binary label for vegetation presence. |
| `shadow_gt` | Binary label for shadow presence. |

## Generated Intermediate Data

### Extracted Frames

| Field | Value |
| --- | --- |
| Directory | `data/frames/<video_name>/` |
| Format | `.jpg` |
| Naming | `frame_0000.jpg`, `frame_0001.jpg`, etc. |

Frames are sampled from the input video using the `--step` interval. For example, `--step 30` saves every 30th source frame.

## Generated Outputs

### Frame Scores

| Field | Value |
| --- | --- |
| File | `outputs/scores.csv` |
| Format | CSV |
| Producer | `pipeline/feature_runner.py` |

Columns currently written:

| Column | Meaning |
| --- | --- |
| `frame` | Extracted frame filename. |
| `water` | Water score from `0.0` to `1.0`. |
| `vegetation` | Vegetation score from `0.0` to `1.0`. |
| `shadow` | Shadow score from `0.0` to `1.0`. |
| `breeding_possible` | `1` when mapped breeding-risk objects are detected, otherwise `0`. |
| `breeding_objects` | Comma-separated mapped categories, or `None`. |

### Annotated Visuals

| Field | Value |
| --- | --- |
| Directory | `outputs/visuals/` |
| Format | `.jpg` |
| Skip flag | `--no-vis` or `--fast` |

These are original frames with score text and YOLO visual labels overlaid. Use them for QA and review, not as source data.

### Heatmaps

| Output | Directory | Format | Skip flag |
| --- | --- | --- | --- |
| Pixel heatmaps | `outputs/heatmap/` | `.jpg` | `--no-heatmap` or `--fast` |
| Block heatmaps | `outputs/block-heatmaps/` | `.jpg` | `--no-heatmap` or `--fast` |

Pixel heatmaps show water, vegetation, and shadow detections at image resolution. Block heatmaps aggregate the same visual signal into coarser regions for easier review.

### Grid Feature JSON

| Field | Value |
| --- | --- |
| Directory | `outputs/grid_features/` |
| Format | `.json` |
| Skip flag | `--no-derived` or `--fast` |

Each frame JSON contains:

- `frame_id`
- `timestamp`
- `cells`

Each grid cell includes pixel bounds and averaged features:

- `water`
- `vegetation`
- `shadow`
- `containers`
- `water_proximity`
- `stagnant_water`

### GeoJSON

| Field | Value |
| --- | --- |
| Directory | `outputs/geojson/` |
| Format | `.geojson` |
| Skip flag | `--no-derived` or `--fast` |

Each file contains a GeoJSON `FeatureCollection` with one polygon per grid cell. Current coordinates are derived from image-relative pixel positions and should be treated as placeholders unless real georeferencing is added.

### Evaluation Metrics

| Output | Path |
| --- | --- |
| ROC panel | `outputs/roc_curves/combined_roc_panel.png` |
| AUC summary | `outputs/roc_curves/roc_summary.csv` |

The evaluator currently scores:

- `water`
- `vegetation`
- `shadow`

ROC/AUC outputs are skipped with `--no-roc` or `--fast`.

## Cleanup Behavior

At the start of a run, `main.py` clears generated artifacts for the selected video and output stage directories:

- `data/frames/<video_name>/`
- `outputs/visuals/`
- `outputs/heatmap/`
- `outputs/block-heatmaps/`
- `outputs/geojson/`
- `outputs/grid_features/`

`outputs/scores.csv` is overwritten by each run. ROC files are overwritten when evaluation runs.
