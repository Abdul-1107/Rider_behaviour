from src.extract_frames import extract_frames
from src.auto_label import auto_label
from src.prepare_dataset import split_dataset

# Step 1: Extract frames
extract_frames("dataset/raw_videos", "dataset/extracted_frames/images")

# Step 2: Auto-label
auto_label(
    "dataset/extracted_frames/images",
    "dataset/extracted_frames/labels"
)

# Step 3: Prepare dataset
split_dataset(
    "dataset/extracted_frames/images",
    "dataset/extracted_frames/labels",
    "dataset/final_dataset"
)

print("✅ Dataset Ready!")