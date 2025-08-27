import os
import shutil
import random
from pathlib import Path


split_data = Path("split data")
Path("C:/Users/sanju/OneDrive/Desktop/Face_Mask_Detection/data",split_data).mkdir(parents=True ,exist_ok = True )

# Paths
dataset_dir = "C:/Users/sanju/OneDrive/Desktop/Face_Mask_Detection/data/raw/data"  # original dataset folder
output_dir = "C:/Users/sanju/OneDrive/Desktop/Face_Mask_Detection/data/split data"  # new structure

# Classes
classes = ["with_mask", "without_mask"]

# Ratios
train_ratio = 0.85
test_ratio = 0.15

for cls in classes:
    cls_dir = os.path.join(dataset_dir, cls)
    images = os.listdir(cls_dir)
    random.shuffle(images)

    # Splits
    train_end = int(train_ratio * len(images))

    train_files = images[:train_end]
    test_files = images[train_end:]

    # Create folders
    for split, file_list in zip(["train","test"], [train_files, test_files]):
        split_dir = os.path.join(output_dir, split, cls)
        os.makedirs(split_dir, exist_ok=True)
        for file in file_list:
            shutil.copy(os.path.join(cls_dir, file), os.path.join(split_dir, file))

print("✅ Dataset split completed!")
