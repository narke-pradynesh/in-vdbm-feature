import os
import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib

def extract_features(img_bgr):
    """
    Extracts pixel-level features for the Random Forest Classifier.
    Args:
        img_bgr: BGR image (numpy array)
    Returns:
        features: numpy array of shape (H*W, num_features)
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # 1. HSV Features (Hue, Saturation, Value)
    h, s, v = cv2.split(hsv)
    
    # 2. Texture Feature: Laplacian (smooth surface indicator)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    laplacian_abs = np.abs(laplacian).astype(np.float32)
    
    # 3. Reflection Feature: Grayscale intensity
    reflection = gray.astype(np.float32)
    
    # Stack features into an array of shape (H, W, num_features)
    features = np.stack([
        h.astype(np.float32), 
        s.astype(np.float32), 
        v.astype(np.float32), 
        laplacian_abs, 
        reflection
    ], axis=-1)
    
    # Flatten to (H*W, num_features)
    return features.reshape(-1, 5)

def create_dataset(images_dir, masks_dir, img_size=(256, 256), samples_per_image=2000):
    """
    Loads images and masks, extracts features, and creates a balanced dataset of pixels.
    """
    X_list = []
    y_list = []
    
    image_files = [f for f in os.listdir(images_dir) if f.endswith('.jpg')]
    
    for img_file in image_files:
        img_path = os.path.join(images_dir, img_file)
        mask_path = os.path.join(masks_dir, img_file.replace('.jpg', '.png'))
        
        if not os.path.exists(mask_path):
            continue
            
        img = cv2.imread(img_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        if img is None or mask is None:
            continue
            
        # Resize to standardized size for consistency and speed
        img = cv2.resize(img, img_size)
        mask = cv2.resize(mask, img_size, interpolation=cv2.INTER_NEAREST)
        
        # Binary mask
        mask = (mask > 127).astype(np.uint8)
        
        features = extract_features(img)
        labels = mask.flatten()
        
        # Balance dataset per image by sampling equal number of water and non-water pixels (if possible)
        water_indices = np.where(labels == 1)[0]
        non_water_indices = np.where(labels == 0)[0]
        
        num_water = len(water_indices)
        num_non_water = len(non_water_indices)
        
        # Sample limited pixels per image to avoid memory limits
        target_samples_per_class = min(samples_per_image // 2, num_water, num_non_water)
        
        if target_samples_per_class > 0:
            sampled_water = np.random.choice(water_indices, target_samples_per_class, replace=False)
            sampled_non_water = np.random.choice(non_water_indices, target_samples_per_class, replace=False)
            
            selected_indices = np.concatenate([sampled_water, sampled_non_water])
            
            X_list.append(features[selected_indices])
            y_list.append(labels[selected_indices])
            
    if not X_list:
        raise ValueError("Could not extract any samples. Check if images and masks align.")
        
    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    
    return X, y

def train_rf():
    dataset_dir = "data/unet_dataset"
    images_dir = os.path.join(dataset_dir, "images")
    masks_dir = os.path.join(dataset_dir, "masks")
    
    if not os.path.exists(images_dir):
        print(f"Error: Directory {images_dir} does not exist.")
        return
        
    print("Extracting features and building dataset...")
    X, y = create_dataset(images_dir, masks_dir)
    print(f"Dataset shape: X={X.shape}, y={y.shape}")
    print(f"Class distribution: 0 (non-water): {np.sum(y == 0)}, 1 (water): {np.sum(y == 1)}")
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training Random Forest Classifier...")
    # Using class_weight='balanced' to further ensure handling of any minor imbalances
    rf = RandomForestClassifier(n_estimators=100, max_depth=15, class_weight='balanced', random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    
    print("Evaluating Model...")
    y_pred = rf.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(classification_report(y_test, y_pred))
    
    os.makedirs("models", exist_ok=True)
    model_path = os.path.join("models", "water_rf.pkl")
    joblib.dump(rf, model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    train_rf()
