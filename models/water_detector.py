import cv2
import numpy as np
import os
import torch
import joblib
from models.unet import UNet

_unet_model = None

def get_unet_model():
    global _unet_model
    if _unet_model is None:
        model_path = os.path.join('models', 'water_unet.pth')
        if os.path.exists(model_path):
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = UNet(n_channels=3, n_classes=1).to(device)
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.eval()
            _unet_model = model
        else:
            _unet_model = False # Checked but not found
    return _unet_model if _unet_model is not False else None

def detect_water_unet(img, model):
    """Deep Learning U-Net Water Detection"""
    device = next(model.parameters()).device
    original_shape = img.shape[:2]
    
    # Preprocess
    img_resized = cv2.resize(img, (256, 256))
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_tensor = torch.from_numpy(img_rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    
    # Inference
    with torch.no_grad():
        logits = model(img_tensor)
        probs = torch.sigmoid(logits)
        mask_pred = (probs > 0.5).squeeze().cpu().numpy()
        
    # Postprocess
    water_mask = (mask_pred * 255).astype(np.uint8)
    water_mask = cv2.resize(water_mask, (original_shape[1], original_shape[0]), interpolation=cv2.INTER_NEAREST)
    
    water_score = np.sum(water_mask == 255) / water_mask.size
    return round(float(water_score), 2), water_mask

_rf_model = None

def get_rf_model():
    global _rf_model
    if _rf_model is None:
        model_path = os.path.join('models', 'water_rf.pkl')
        if os.path.exists(model_path):
            _rf_model = joblib.load(model_path)
        else:
            _rf_model = False
    return _rf_model if _rf_model is not False else None

def extract_features(img_bgr):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    h, s, v = cv2.split(hsv)
    
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    laplacian_abs = np.abs(laplacian).astype(np.float32)
    
    reflection = gray.astype(np.float32)
    
    features = np.stack([
        h.astype(np.float32), 
        s.astype(np.float32), 
        v.astype(np.float32), 
        laplacian_abs, 
        reflection
    ], axis=-1)
    
    return features.reshape(-1, 5)

def detect_water_rf(img, model):
    """Deep Learning Random Forest Water Detection using Probabilities"""
    original_shape = img.shape[:2]
    img_resized = cv2.resize(img, (256, 256))
    
    features = extract_features(img_resized)
    
    # 1. Use Probabilities instead of hard thresholds
    y_scores = model.predict_proba(features)[:, 1]
    
    mask_pred = (y_scores > 0.5).astype(np.uint8)
    mask_pred = mask_pred.reshape((256, 256))
    
    water_mask = (mask_pred * 255).astype(np.uint8)
    water_mask = cv2.resize(water_mask, (original_shape[1], original_shape[0]), interpolation=cv2.INTER_NEAREST)
    
    water_score = np.mean(y_scores)
    return round(float(water_score), 2), water_mask

def detect_water(img):
    """
    Main detection entrypoint. 
    Uses Random Forest pixel-wise model if trained model exists,
    otherwise falls back to U-Net.
    """
    rf = get_rf_model()
    if rf is not None:
        return detect_water_rf(img, rf)
        
    unet = get_unet_model()
    if unet is not None:
        return detect_water_unet(img, unet)
    
    # Fallback if no models are trained (return 0)
    return 0.0, np.zeros(img.shape[:2], dtype=np.uint8)

if __name__ == "__main__":
    dummy = np.zeros((100, 100, 3), dtype=np.uint8)
    print(f"Water Score: {detect_water(dummy)}")
