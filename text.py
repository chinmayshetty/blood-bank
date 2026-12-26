# Blood Cell Dataset Viewer
# Install: pip install kagglehub[pandas-datasets]

import kagglehub
from kagglehub import KaggleDatasetAdapter

# Load blood cell detection dataset
print("Loading blood cell dataset...")
df = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "draaslan/blood-cell-detection-dataset",
    "annotations.csv",
)

print("\n" + "="*60)
print("BLOOD CELL DETECTION DATASET")
print("="*60)
print(f"\nTotal Records: {len(df)}")
print(f"Unique Images: {df['image'].nunique()}")
print(f"\nCell Types:")
for cell_type, count in df['label'].value_counts().items():
    print(f"  - {cell_type.upper()}: {count} detections")

print(f"\nDataset Columns: {df.columns.tolist()}")
print("\nFirst 10 records:")
print(df.head(10))

print("\n" + "="*60)
print("To detect blood cells in your images:")
print("Run: python blood_cell_detector.py")
print("="*60)