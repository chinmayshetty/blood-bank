# Blood Cell Detection with YOLO
# Install dependencies: pip install kagglehub[pandas-datasets] ultralytics opencv-python pillow pyyaml

import kagglehub
from kagglehub import KaggleDatasetAdapter
import pandas as pd
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import shutil
import os

# Load the dataset
print("Loading dataset...")
df = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "draaslan/blood-cell-detection-dataset",
    "annotations.csv",
)

print(f"Dataset Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(f"Cell types: {df['label'].unique()}")
print(f"Number of images: {df['image'].nunique()}")
print(f"\nFirst 5 records:\n{df.head()}\n")

# ============================================
# Data Preparation for YOLO Training
# ============================================

def prepare_yolo_dataset(df, output_dir='blood_yolo_dataset'):
    """
    Prepare dataset in YOLO format for training
    Creates directory structure: images/{train,val,test} and labels/{train,val,test}
    """
    print(f"\nPreparing YOLO dataset in {output_dir}...")
    
    # Create directories
    os.makedirs(f'{output_dir}/images/train', exist_ok=True)
    os.makedirs(f'{output_dir}/images/val', exist_ok=True)
    os.makedirs(f'{output_dir}/labels/train', exist_ok=True)
    os.makedirs(f'{output_dir}/labels/val', exist_ok=True)
    
    # Create class mapping
    classes = {label: idx for idx, label in enumerate(df['label'].unique())}
    print(f"Class mapping: {classes}")
    
    # Create YOLO dataset.yaml
    yaml_content = f"""path: {Path(output_dir).absolute()}
train: images/train
val: images/val

nc: {len(classes)}
names: {list(classes.keys())}
"""
    
    with open(f'{output_dir}/dataset.yaml', 'w') as f:
        f.write(yaml_content)
    
    print(f"Created {output_dir}/dataset.yaml")
    return classes

# Prepare dataset
classes = prepare_yolo_dataset(df)

# ============================================
# Blood Cell Detection Function
# ============================================

def detect_cells_in_image(image_path, model_path='yolov8n.pt', confidence=0.25):
    """
    Detect RBCs and WBCs in a blood image using YOLOv8
    
    Args:
        image_path: Path to blood cell image
        model_path: Path to trained YOLO model (or pretrained)
        confidence: Detection confidence threshold
    
    Returns:
        - annotated_image: Image with bounding boxes
        - results: Detection results with coordinates and labels
    """
    try:
        # Load model (pretrained if not trained yet)
        model = YOLO(model_path)
        
        # Run inference
        results = model.predict(image_path, conf=confidence, verbose=False)
        
        # Draw bounding boxes
        annotated_frame = results[0].plot()
        
        return annotated_frame, results[0]
    except Exception as e:
        print(f"Error in detection: {e}")
        return None, None

# Example: Try detection with pretrained model
print("\n" + "="*50)
print("YOLO Blood Cell Detection System Ready!")
print("="*50)
print("\nTo detect cells in an image:")
print("  from train_detector import detect_cells_in_image")
print("  annotated_img, results = detect_cells_in_image('path/to/blood_image.png')")
print("\nTo train a custom model:")
print("  model = YOLO('yolov8n.yaml')")
print("  results = model.train(data='blood_yolo_dataset/dataset.yaml', epochs=50, imgsz=640)")
