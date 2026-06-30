import cv2
import numpy as np
import os
import argparse

def generate_pseudo_labels(frames_dir, output_dir="data/unet_dataset"):
    images_dir = os.path.join(output_dir, "images")
    masks_dir = os.path.join(output_dir, "masks")
    debug_dir = os.path.join(output_dir, "debug_masks")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(masks_dir, exist_ok=True)
    os.makedirs(debug_dir, exist_ok=True)
    
    files = [f for f in os.listdir(frames_dir) if f.endswith('.jpg')]
    print(f"Generating pseudo-labels for {len(files)} frames...")
    
    kernel = np.ones((5,5), np.uint8)
    
    for file in files:
        img_path = os.path.join(frames_dir, file)
        frame = cv2.imread(img_path)
        if frame is None:
            continue
            
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 1. HSV water detection
        mask_blue = cv2.inRange(hsv, (90, 50, 50), (130, 255, 255))
        mask_brown = cv2.inRange(hsv, (10, 50, 50), (30, 255, 255))
        water_mask = cv2.bitwise_or(mask_blue, mask_brown)
        
        # 2. Clean masks (VERY IMPORTANT)
        water_mask = cv2.morphologyEx(water_mask, cv2.MORPH_OPEN, kernel)
        water_mask = cv2.morphologyEx(water_mask, cv2.MORPH_CLOSE, kernel)
        
        # 3. Remove small regions
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(water_mask)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] < 500:
                water_mask[labels == i] = 0
                
        # 4. Improve pseudo-label quality (key trick)
        # Texture filtering: removes rough surfaces
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        texture = cv2.convertScaleAbs(lap)
        water_mask[texture > 15] = 0
        
        # Shadow confusion removal
        mean_val = np.mean(gray)
        shadow = gray < 0.6 * mean_val
        water_mask[shadow] = 0
        
        # Confidence filtering: Only keep high-confidence labels
        mask_area = np.sum(water_mask == 255)
        if mask_area < 1000:  # If barely any water, discard frame to prevent bad samples
            continue
            
        # 5. Debug step: VISUALIZE masks
        # Instead of cv2.imshow which blocks, we save an overlay to quickly review
        overlay = frame.copy()
        overlay[water_mask == 255] = [255, 0, 0] # Color water blue
        debug_img = cv2.addWeighted(frame, 0.5, overlay, 0.5, 0)
        cv2.imwrite(os.path.join(debug_dir, file), debug_img)
        
        # Save auto-label dataset
        cv2.imwrite(os.path.join(images_dir, file), frame)
        cv2.imwrite(os.path.join(masks_dir, file.replace('.jpg', '.png')), water_mask)

    print(f"Pseudo-labels successfully generated and saved to {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", required=True, help="Directory containing frames (e.g. data/frames/sample4)")
    args = parser.parse_args()
    generate_pseudo_labels(args.frames)
