import argparse
import os
from ultralytics import YOLO

def train_container_model(data_yaml, epochs=50, imgsz=640, output_dir="models"):
    print(f"Training YOLOv8 on dataset: {data_yaml}")
    
    if not os.path.exists(data_yaml):
        print(f"Error: Could not find {data_yaml}. If using Roboflow, make sure to export in YOLOv8 format and pass the provided data.yaml path.")
        return

    # Load base model (YOLOv8 nano is good for fast inference)
    model = YOLO("yolov8n.pt")
    
    # Train the model
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        project="runs/detect",
        name="train_containers"
    )
    
    # Save the best weights to our models directory
    os.makedirs(output_dir, exist_ok=True)
    best_weights = "runs/detect/train_containers/weights/best.pt"
    
    if os.path.exists(best_weights):
        target_path = os.path.join(output_dir, "yolo_containers.pt")
        import shutil
        shutil.copy(best_weights, target_path)
        print(f"Training complete! Best model saved to {target_path}")
    else:
        print("Training completed, but couldn't find the best weights file.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLOv8 for Container Detection")
    parser.add_argument("--data", type=str, default="container_dataset.yaml", help="Path to your dataset YAML file (e.g., from Roboflow)")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs to train")
    args = parser.parse_args()
    
    train_container_model(args.data, epochs=args.epochs)
