
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
SPLITS_FILE = PROJECT_ROOT / "data" / "splits.csv"
OUTPUT_FILE = PROJECT_ROOT / "reports" / "augmentation_grid.png"


# Load one training image
df = pd.read_csv(SPLITS_FILE)
train_df = df[df["split"] == "train"]

if train_df.empty:
    raise ValueError("No training images found.")

image_path = RAW_DIR / train_df.iloc[0]["path"]
image = Image.open(image_path).convert("RGB")


# Individual augmentations
resize = transforms.Resize((224, 224))
horizontal_flip = transforms.RandomHorizontalFlip(p=1.0)
rotation = transforms.RandomRotation(degrees=(15, 15))
color_jitter = transforms.ColorJitter(
    brightness=0.2,
    contrast=0.2,
    saturation=0.2
)

# Generate images
original = resize(image)
flipped = horizontal_flip(original)
rotated = rotation(original)
jittered = color_jitter(original)

# Combined training transformation


final_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

final_tensor = final_transform(image)

# Undo normalization for visualization
mean = final_tensor.new_tensor(
    [0.485, 0.456, 0.406]
).view(3, 1, 1)

std = final_tensor.new_tensor(
    [0.229, 0.224, 0.225]
).view(3, 1, 1)

final_image = (final_tensor * std + mean).clamp(0, 1)
final_image = final_image.permute(1, 2, 0).numpy()


# Create visualization
images = [
    original,
    flipped,
    rotated,
    jittered,
    final_image
]

titles = [
    "Original / Resized",
    "Horizontal Flip",
    "Rotation",
    "Color Jitter",
    "Combined Augmentation"
]

fig, axes = plt.subplots(1, 5, figsize=(18, 4))

for ax, img, title in zip(axes, images, titles):
    ax.imshow(img)
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUTPUT_FILE, dpi=200, bbox_inches="tight")
plt.show()

print(f"Augmentation grid saved to: {OUTPUT_FILE}")
