
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
SPLITS_FILE = PROJECT_ROOT / "data" / "splits.csv"
OUTPUT_FILE = PROJECT_ROOT / "reports" / "augmentation_grid.png"


# ==========================================
# 2. LOAD DATASET
# ==========================================

print("Loading dataset...")

if not SPLITS_FILE.exists():
    raise FileNotFoundError(
        f"Splits file not found: {SPLITS_FILE}"
    )

df = pd.read_csv(SPLITS_FILE)

required_columns = {"path", "label", "split"}

if not required_columns.issubset(df.columns):
    raise ValueError(
        f"Missing required columns. Found: {list(df.columns)}"
    )

train_df = df[df["split"] == "train"].copy()

if train_df.empty:
    raise ValueError("No training images found!")


# ==========================================
# 3. SELECT 4 DIFFERENT CLASSES
# ==========================================

representatives = (
    train_df.groupby("label", sort=True)
    .first()
    .head(4)
    .reset_index()
)

if len(representatives) < 4:
    raise ValueError("At least 4 classes are required.")

print("Selected classes:")
print(representatives["label"].tolist())


# ==========================================
# 4. DEFINE AUGMENTATIONS
# ==========================================

resize = transforms.Resize((224, 224))

horizontal_flip = transforms.RandomHorizontalFlip(p=1.0)

rotation = transforms.RandomRotation(degrees=15)

brightness = transforms.ColorJitter(
    brightness=(1.2, 1.2)
)

contrast = transforms.ColorJitter(
    contrast=(1.2, 1.2)
)

color_jitter = transforms.ColorJitter(
    brightness=0.2,
    contrast=0.2,
    saturation=0.2
)


# ==========================================
# 5. AUGMENTATION TITLES
# ==========================================

column_titles = [
    "Original",
    "Horizontal Flip\n(training p=0.5)",
    "Rotation\n(±15 degrees)",
    "Brightness\n(×1.2)",
    "Contrast\n(×1.2)",
    "Color Jitter\n(B±0.2, C±0.2, S±0.2)"
]


# ==========================================
# 6. CREATE GRID
# ==========================================

fig, axes = plt.subplots(
    nrows=4,
    ncols=6,
    figsize=(16, 11)
)

for row_index, (_, row) in enumerate(
    representatives.iterrows()
):

    image_path = RAW_DIR / str(row["path"])

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    image = Image.open(image_path).convert("RGB")

    original = resize(image)

    augmented_images = [
        original,
        horizontal_flip(original),
        rotation(original),
        brightness(original),
        contrast(original),
        color_jitter(original)
    ]

    for col_index, augmented_image in enumerate(
        augmented_images
    ):

        ax = axes[row_index, col_index]

        ax.imshow(augmented_image)

        if row_index == 0:
            ax.set_title(
                column_titles[col_index],
                fontsize=9,
                fontweight="bold"
            )

        ax.axis("off")

    # Class name on the left
    axes[row_index, 0].set_ylabel(
        str(row["label"]),
        fontsize=8,
        rotation=0,
        labelpad=65,
        va="center"
    )


# ==========================================
# 7. SAVE FIGURE
# ==========================================

fig.suptitle(
    "Butterfly Dataset - Data Augmentation Examples",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout(
    rect=[0, 0, 1, 0.95]
)

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

fig.savefig(
    OUTPUT_FILE,
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)


# ==========================================
# 8. PRINT RESULTS
# ==========================================

print("\n================================")
print("Augmentation Grid Created!")
print("================================")

print(f"Output: {OUTPUT_FILE}")
print(f"Number of classes: {len(representatives)}")
print("Images per class: 6")
print("Total panels: 24")

