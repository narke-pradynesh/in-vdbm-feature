# Execution Guide

This guide explains how to run, test, and retrain the drone CV pipeline.

## Prerequisites

Use Python 3.10+ and install the required packages:

```bash
pip install opencv-python numpy pandas matplotlib scikit-learn scipy pillow pyyaml joblib ultralytics torch
```

Notes:

- `ultralytics` is required for YOLOv8-based object detection and visual labels.
- `torch` is required if the water detector falls back to the U-Net model.
- The active breeding-object path is local YOLO inference through `utils/yolo_helper.py`; no cloud API is required for the default run.

## Standard Runs

Run the pipeline on the first supported video in `data/raw_videos/`:

```bash
python main.py
```

Run the pipeline on a specific video:

```bash
python main.py --video data/raw_videos/sample.mp4 --step 30
```

Run a faster smoke test:

```bash
python main.py --fast
```

`--fast` automatically picks a video if `--video` is omitted, uses a default sampling step of `120`, and skips derived outputs, visual outputs, heatmaps, and ROC evaluation.

## CLI Arguments

| Argument | Required | Default | Description |
| --- | --- | --- | --- |
| `--video` | No | First `.mp4`, `.avi`, `.mov`, or `.mkv` in `data/raw_videos/` | Path to the input drone video. |
| `--step` | No | `30`, or `120` with `--fast` | Frame sampling interval. A lower value analyzes more frames and takes longer. |
| `--fast` | No | Off | Runs a quick smoke test by sampling fewer frames and skipping heavier output stages. |
| `--no-derived` | No | Off | Skips grid JSON and GeoJSON derived feature exports. |
| `--no-vis` | No | Off | Skips annotated frame outputs in `outputs/visuals/`. |
| `--no-heatmap` | No | Off | Skips pixel and block heatmap outputs. |
| `--no-roc` | No | Off | Skips ROC/AUC evaluation. |

## Execution Lifecycle

`main.py` runs these stages:

1. Creates required data and output directories if they do not exist.
2. Resolves the input video from `--video` or `data/raw_videos/`.
3. Cleans generated frame, visual, heatmap, GeoJSON, and grid JSON artifacts for the selected run.
4. Extracts sampled `.jpg` frames into `data/frames/<video_name>/`.
5. Runs water, vegetation, shadow, and breeding-object detection for each extracted frame.
6. Writes frame-level scores to `outputs/scores.csv`.
7. Generates optional annotated visuals, heatmaps, grid JSON, and GeoJSON outputs unless skipped.
8. Generates ROC/AUC outputs unless skipped. If a matching ground truth CSV is missing, the pipeline creates pseudo-ground-truth so the evaluation stage can complete.

## Training the Water Model

Retrain the Random Forest water detector from images and masks in `data/unet_dataset/`:

```bash
python pipeline/train_rf_water.py
```

Expected training folders:

| Path | Contents |
| --- | --- |
| `data/unet_dataset/images/` | RGB training images as `.jpg` files. |
| `data/unet_dataset/masks/` | Binary water masks as `.png` files with matching base names. |

The script writes the trained model to:

```text
models/water_rf.pkl
```

The runtime water detector uses `models/water_rf.pkl` when available. If it is missing, it tries `models/water_unet.pth`; if both are missing, water scores fall back to `0.0`.
