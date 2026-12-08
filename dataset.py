import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


class ButterflyDataset(Dataset):
    """Returns (image_tensor, label_idx). Set cache=True to keep decoded
    PIL images in RAM (~1 GB for all 6,499 images at 224x224)."""

    def __init__(self, dataframe, raw_dir, class_to_idx, transform=None, cache=False):
        self.dataframe = dataframe.reset_index(drop=True)
        self.raw_dir = Path(raw_dir)
        self.class_to_idx = class_to_idx
        self.transform = transform
        self._paths = [self.raw_dir / p for p in self.dataframe["path"]]
        self._labels = [class_to_idx[l] for l in self.dataframe["label"]]
        self._cache = [self._load(p) for p in self._paths] if cache else None

    @staticmethod
    def _load(path):
        with Image.open(path) as im:
            return im.convert("RGB")

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        image = self._cache[index] if self._cache is not None else self._load(self._paths[index])
        if self.transform is not None:
            image = self.transform(image)
        return image, self._labels[index]


def _seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def create_dataloaders(train_ds, val_ds, test_ds, batch_size=32, num_workers=0, seed=42):
    generator = torch.Generator()
    generator.manual_seed(seed)
    common = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        worker_init_fn=_seed_worker,
    )
    train_loader = DataLoader(train_ds, shuffle=True, generator=generator, **common)
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    test_loader = DataLoader(test_ds, shuffle=False, **common)
    return train_loader, val_loader, test_loader