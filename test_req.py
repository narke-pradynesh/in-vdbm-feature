import requests
import base64

def test_urls():
    api_key = "LD9wuJmyTaDFxHJuMOxy"
    workspace = "gandhali-sanas"
    workflow = "container-detection-with-grid-mapping-and-alerts-1777555471646"
    
    urls = [
        f"https://detect.roboflow.com/infer/workflows/{workspace}/{workflow}?api_key={api_key}",
        f"https://detect.roboflow.com/gandhali-sanas/container-detection-with-grid-mapping-and-alerts-1777555471646?api_key={api_key}",
        f"https://api.roboflow.com/infer/workflows/{workspace}/{workflow}?api_key={api_key}"
    ]
    
    import cv2
    import numpy as np
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    _, img_encoded = cv2.imencode('.jpg', img)
    img_b64 = base64.b64encode(img_encoded.tobytes()).decode('utf-8')
    
    for url in urls:
        print(f"Testing {url}")
        try:
            # Try as raw image body
            headers = {"Content-Type": "application/x-www-form-urlencoded"}
            resp = requests.post(url, data=img_b64, headers=headers)
            print("  Raw Body Status:", resp.status_code)
            print("  Raw Body Resp:", resp.text[:100])
        except Exception as e:
            print("  Raw Error:", e)
            
        try:
            # Try as workflow json
            payload = {
                "inputs": {
                    "image": {"type": "base64", "value": img_b64}
                }
            }
            resp = requests.post(url, json=payload, headers={"Content-Type": "application/json"})
            print("  JSON Body Status:", resp.status_code)
            print("  JSON Body Resp:", resp.text[:100])
        except Exception as e:
            print("  JSON Error:", e)

if __name__ == "__main__":
    test_urls()
