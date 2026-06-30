import os
from ultralytics import YOLO

# Shared YOLOv8 model instances to avoid reloading
_model = None
_container_model = None

def get_yolo_model():
    global _model
    if _model is None:
        # Load the pre-trained YOLOv8 model
        # 'n' for nano is very fast for real-time drone processing
        _model = YOLO('yolov8n.pt')
    return _model

def get_container_model():
    global _container_model
    if _container_model is None:
        model_path = os.path.join('models', 'yolo_containers.pt')
        if os.path.exists(model_path):
            _container_model = YOLO(model_path)
        else:
            _container_model = False # Checked but not found
    return _container_model if _container_model is not False else None

def get_detections(img, conf=0.5):
    model = get_yolo_model()
    results = model(img, conf=conf, verbose=False)
    return results[0]

def get_container_detections(img, conf=0.25):
    model = get_container_model()
    if model is None:
        return None
    results = model(img, conf=conf, verbose=False)
    return results[0]


def get_breeding_object_summary(img, conf=0.25):
    """
    Local-only (no API) breeding possibility signal based on YOLO labels.

    Note: With the default COCO model (`yolov8n.pt`), only a subset of the
    user's requested objects are detectable (e.g., bottle, potted plant, vase).
    For full coverage you would need a custom-trained model; we still provide a
    best-effort mapping here.
    """
    results = get_detections(img, conf=conf)
    names = getattr(results, "names", {}) or {}

    # Map YOLO/COCO labels -> the user's breeding-risk object categories
    label_to_category = {
        # bottles / plastic containers
        "bottle": ["Plastic Containers", "Glass bottle"],
        "wine glass": ["Glass bottle"],
        "cup": ["Plastic Containers"],
        "bowl": ["Plastic Containers", "Mud pots"],

        # pots / planters
        "potted plant": ["Flower pot"],
        "vase": ["Flower pot", "Mud pots"],

        # waste proxy
        "trash can": ["Solid waste"],
    }

    categories = []
    boxes_xyxy = []
    if results is not None and hasattr(results, "boxes") and results.boxes is not None:
        try:
            for box, cls_id in zip(results.boxes.xyxy, results.boxes.cls):
                cls_name = names.get(int(cls_id), str(int(cls_id)))
                if cls_name in label_to_category:
                    categories.extend(label_to_category[cls_name])
                    boxes_xyxy.append([int(v) for v in box[:4]])
        except Exception:
            # If ultralytics returns an unexpected structure, fail closed.
            categories = []
            boxes_xyxy = []

    # de-dup while preserving order
    seen = set()
    uniq_categories = []
    for c in categories:
        if c not in seen:
            uniq_categories.append(c)
            seen.add(c)

    return {
        "breeding_possible": bool(uniq_categories),
        "breeding_objects": uniq_categories,
        "boxes_xyxy": boxes_xyxy,
    }
