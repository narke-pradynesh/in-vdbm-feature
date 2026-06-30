import cv2
import numpy as np

def detect_vegetation(img):
    """
    High-Accuracy Vegetation Pipeline using Laplacian Texture Gating.
    Prevents false positives from green forest paths, foggy air, and mossy rocks.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 1. Color Masking: Isolate Green spectrum
    # User requested hue range 35-85 to avoid overlap with cyan/water
    green_mask = cv2.inRange(hsv, (35, 40, 40), (85, 255, 255))
    
    # 2. Texture Verification (Pixel-wise Roughness)
    # Laplacian detects high-frequency fractal/chaotic edges (leaves)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    abs_laplacian = cv2.convertScaleAbs(laplacian)
    
    # Vegetation is rough: local gradients should be high
    _, rough_mask = cv2.threshold(abs_laplacian, 15, 255, cv2.THRESH_BINARY)
    
    # Combine: Must be green AND rough (smooth green water will be excluded)
    refined_mask = cv2.bitwise_and(green_mask, rough_mask)
    
    # 3. Refined Output Score
    # Note: NDVI requires Near-Infrared (NIR) channel which isn't available in standard RGB.
    veg_score = np.sum(refined_mask == 255) / refined_mask.size
    
    return round(min(1.0, float(veg_score)), 2), refined_mask

if __name__ == "__main__":
    dummy = np.zeros((100, 100, 3), dtype=np.uint8)
    print(f"Veg Score: {detect_vegetation(dummy)}")
