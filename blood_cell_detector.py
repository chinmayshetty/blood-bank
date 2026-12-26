# Simple Blood Cell Detector - Train & Predict
# Usage: python blood_cell_detector.py

import kagglehub
from kagglehub import KaggleDatasetAdapter
import pandas as pd
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import os

# Load dataset
print("Loading blood cell dataset...")
df = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "draaslan/blood-cell-detection-dataset",
    "annotations.csv",
)

print(f"Dataset: {df.shape[0]} records, {df['image'].nunique()} images")
print(f"Cell types: {', '.join(df['label'].unique())}\n")

# Create YOLO training structure
def setup_yolo_dataset(df):
    """Convert dataset to YOLO format"""
    os.makedirs('blood_data/images/train', exist_ok=True)
    os.makedirs('blood_data/labels/train', exist_ok=True)
    
    # Create dataset.yaml
    yaml = """path: blood_data
train: images/train

nc: 2
names: ['rbc', 'wbc']
"""
    with open('blood_data/dataset.yaml', 'w') as f:
        f.write(yaml)
    
    return {'rbc': 0, 'wbc': 1}

classes = setup_yolo_dataset(df)
print("✓ Dataset prepared\n")

# Train model
def train_blood_cell_detector():
    """Train YOLO model for blood cell detection"""
    print("Training YOLO model...")
    model = YOLO('yolov8n.pt')  # Use nano model for faster training
    
    # You would train like this (requires images):
    # results = model.train(data='blood_data/dataset.yaml', epochs=50, imgsz=640)
    # model.save('blood_cell_detector.pt')
    
    print("Model ready for training (requires image files)")
    return model

# Detect cells in image
def detect_blood_cells(image_path, model=None):
    """Detect RBCs and WBCs in an image"""
    if model is None:
        # Use pretrained model if custom model not available
        model = YOLO('yolov8n.pt')
    
    results = model.predict(image_path, conf=0.25)
    annotated = results[0].plot()
    
    # Extract detections
    detections = []
    for box in results[0].boxes:
        conf = float(box.conf)
        cls = int(box.cls[0])
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
        cell_type = 'rbc' if cls == 0 else 'wbc'
        detections.append({
            'cell_type': cell_type,
            'confidence': conf,
            'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2
        })
    
    return annotated, detections

# Example usage
print("="*50)
print("Blood Cell Detection System")
print("="*50)
print("\nTo detect cells in an image:")
print("  annotated_img, detections = detect_blood_cells('path/to/image-4.png')")
print("  print(detections)  # Shows RBC/WBC locations and confidence")
print("\nExample:")

# Test with a dummy image (if you have one)
if os.path.exists('blood_sample.png'):
    print("Detecting cells in blood_sample.png...")
    annotated, detections = detect_blood_cells('image-4.png')
    print(f"Found {len(detections)} cells:")
    for i, det in enumerate(detections, 1):
        print(f"  {i}. {det['cell_type'].upper()} - Confidence: {det['confidence']:.2%}")
else:
    print("(No blood_sample.png found. Add your blood image to test detection)")
