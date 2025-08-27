from pathlib import Path
import os

folders = [
    "data",
    "Notebooks",
    "models",
    "scripts"
    
]
for folder in folders :
    Path("C:/Users/sanju/OneDrive/Desktop/Face_Mask_Detection", folder).mkdir(parents=True,
                                      exist_ok=True)
    
print("Folders created successfully!")