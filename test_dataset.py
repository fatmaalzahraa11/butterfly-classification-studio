"""Dataset / transforms tests (needs torch + torchvision + the images on disk).

Run:  pytest tests/test_dataset.py -v
Leakage / integrity checks live in tests/test_data_leakage.py.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import ButterflyDataset, create_dataloaders  # noqa: E402
from src.data.transforms import get_eval_transforms, get_train_transforms  # noqa: E402

RAW_DIR = PROJECT_ROOT / "data" / "raw"
SPLITS_FILE = PROJECT_ROOT / "data" / "splits.csv"


@pytest.fixture(scope="module")
def frame():
    df = pd.read_csv(SPLITS_FILE)
    if not (RAW_DIR / df["path"].iloc[0]).is_file():
        pytest.skip("images not found under data/raw/")
    return df


@pytest.fixture(scope="module")
def class_to_idx(frame):
    return {c: i for i, c in enumerate(sorted(frame["label"].unique()))}


def make_dataset(frame, class_to_idx, split, transform, cache=False):
    return ButterflyDataset(
        dataframe=frame[frame["split"] == split].copy(),
        raw_dir=RAW_DIR,
        class_to_idx=class_to_idx,
        transform=transform,
        cache=cache,
    )


@pytest.fixture(scope="module")
def dataset(frame, class_to_idx):
    return make_dataset(frame, class_to_idx, "train", get_eval_transforms())


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_dataset_length_matches_splits_csv(frame, class_to_idx, split):
    ds = make_dataset(frame, class_to_idx, split, get_eval_transforms())
    assert len(ds) == (frame["split"] == split).sum() > 0


def test_image_loading(dataset):
    image, label = dataset[0]
    assert isinstance(image, torch.Tensor)
    assert isinstance(label, int)


def test_image_tensor_shape_and_dtype(dataset):
    image, _ = dataset[0]
    assert image.shape == (3, 224, 224)
    assert image.dtype == torch.float32


def test_labels_in_valid_range(dataset, class_to_idx):
    for i in range(min(200, len(dataset))):
        _, label = dataset[i]
        assert 0 <= label < len(class_to_idx)


def test_all_classes_mapped(frame, class_to_idx):
    assert len(class_to_idx) == frame["label"].nunique()


def test_dataloader_batch_shape(dataset):
    bs = min(32, len(dataset))
    images, labels = next(iter(DataLoader(dataset, batch_size=bs, shuffle=False)))
    assert images.shape == (bs, 3, 224, 224)
    assert labels.shape == (bs,)


def test_eval_transform_is_deterministic(frame, class_to_idx):
    ds = make_dataset(frame, class_to_idx, "val", get_eval_transforms())
    assert torch.equal(ds[0][0], ds[0][0])


def test_train_transform_is_random(frame, class_to_idx):
    ds = make_dataset(frame, class_to_idx, "train", get_train_transforms())
    torch.manual_seed(0)
    first = ds[0][0]
    differs = any(not torch.equal(first, ds[0][0]) for _ in range(10))
    assert differs, "training augmentation never changed the image"


def test_dataloader_seed_gives_same_order(frame, class_to_idx):
    t = get_eval_transforms()

    def order(seed):
        train_loader = create_dataloaders(
            make_dataset(frame, class_to_idx, "train", t),
            make_dataset(frame, class_to_idx, "val", t),
            make_dataset(frame, class_to_idx, "test", t),
            batch_size=16, num_workers=0, seed=seed,
        )[0]
        return torch.cat([labels for _, labels in train_loader])

    assert torch.equal(order(123), order(123))      # same seed -> same order
    assert not torch.equal(order(123), order(456))  # different seed -> different order


def test_no_split_paths_overlap_in_datasets(frame, class_to_idx):
    t = get_eval_transforms()
    sets = {
        s: set(make_dataset(frame, class_to_idx, s, t).dataframe["path"])
        for s in ("train", "val", "test")
    }
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"]
                or sets["val"] & sets["test"])


def test_cache_matches_no_cache(frame, class_to_idx):
    small = frame[frame["split"] == "train"].head(8).copy()
    kw = dict(dataframe=small, raw_dir=RAW_DIR, class_to_idx=class_to_idx,
              transform=get_eval_transforms())
    plain = ButterflyDataset(**kw, cache=False)
    cached = ButterflyDataset(**kw, cache=True)
    for i in range(len(small)):
        assert torch.equal(plain[i][0], cached[i][0])
        assert plain[i][1] == cached[i][1]