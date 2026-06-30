import cv2
import numpy as np
import requests
import base64

def detect_containers_roboflow(image_path, img_shape):
    """
    Calls Roboflow Serverless API for container detection workflow via REST.
    Returns:
        container_mask: numpy array
        count: int
        types: list of strings
    """
    container_mask = np.zeros(img_shape[:2], dtype=np.uint8)
    count = 0
    types = []

    api_key = "LD9wuJmyTaDFxHJuMOxy"
    workspace = "gandhali-sanas"
    workflow = "container-detection-with-grid-mapping-and-alerts-1777555471646"
    url = f"https://detect.roboflow.com/infer/workflows/{workspace}/{workflow}?api_key={api_key}"

    try:
        # Load and encode image to base64
        img = cv2.imread(image_path)
        if img is None:
            return container_mask, 0, []
            
        _, img_encoded = cv2.imencode('.jpg', img)
        img_b64 = base64.b64encode(img_encoded.tobytes()).decode('utf-8')
        
        payload = {
            "inputs": {
                "image": {"type": "base64", "value": img_b64}
            }
        }
        
        headers = {"Content-Type": "application/json"}
        resp = requests.post(url, json=payload, headers=headers)
        
        if resp.status_code == 200:
            result = resp.json()
            outputs = result.get('outputs', [])
            if not isinstance(outputs, list):
                outputs = [outputs]
                
            for out in outputs:
                predictions = out.get('predictions', []) if isinstance(out, dict) else []
                if not predictions and isinstance(out, dict):
                    # recursively search for predictions
                    for k, v in out.items():
                        if isinstance(v, dict) and 'predictions' in v:
                            predictions = v['predictions']
                            break
                            
                for p in predictions:
                    if 'x' in p and 'y' in p and 'width' in p and 'height' in p:
                        x_center, y_center = p['x'], p['y']
                        w, h = p['width'], p['height']
                        
                        x1 = int(x_center - w/2)
                        y1 = int(y_center - h/2)
                        x2 = int(x_center + w/2)
                        y2 = int(y_center + h/2)
                        
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(img_shape[1], x2), min(img_shape[0], y2)
                        
                        container_mask[y1:y2, x1:x2] = 255
                        
                    label = p.get('class', 'container')
                    types.append(label)
                    
            count = len(types)
            return container_mask, count, types
        else:
            print(f"Roboflow API returned status {resp.status_code}: {resp.text[:100]}")
            
    except Exception as e:
        print(f"Roboflow API Error: {e}")
        
    # Fallback to local YOLO if API fails (e.g., 401 Unauthorized, Network Error)
    print("Falling back to local YOLO detection for containers.")
    try:
        from utils.yolo_helper import get_container_detections
        container_results = get_container_detections(img, conf=0.25)
        
        if container_results and hasattr(container_results, 'boxes') and container_results.boxes:
            for box, cls_id in zip(container_results.boxes.xyxy, container_results.boxes.cls):
                x1, y1, x2, y2 = map(int, box[:4])
                container_mask[y1:y2, x1:x2] = 255
                label = container_results.names[int(cls_id)] if hasattr(container_results, 'names') else 'container'
                types.append(label)
                
            count = len(types)
    except Exception as e:
        print("Fallback YOLO also failed:", e)
        
    return container_mask, count, types
