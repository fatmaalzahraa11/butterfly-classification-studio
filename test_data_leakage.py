"""Data-integrity and leakage tests. Needs only pandas + Pillow (no torch).

Run:  pytest tests/test_data_leakage.py -v
Hash tests are skipped automatically if the images are not on disk.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.integrity import find_duplicate_groups  # noqa: E402

RAW_DIR = PROJECT_ROOT / "data" / "raw"
SPLITS_FILE = PROJECT_ROOT / "data" / "splits.csv"
SPLITS = ("train", "val", "test")


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(SPLITS_FILE)


@pytest.fixture(scope="module")
def images_available(df):
    return all((RAW_DIR / p).is_file() for p in df["path"].head(50))


def test_columns_and_no_nulls(df):
    assert list(df.columns) == ["path", "label", "split"]
    assert not df.isnull().any().any()


def test_only_valid_split_names(df):
    assert set(df["split"]) == set(SPLITS)


def test_no_path_appears_twice_or_in_two_splits(df):
    assert not df["path"].duplicated().any()


def test_no_path_overlap_between_splits(df):
    sets = {s: set(df.loc[df["split"] == s, "path"]) for s in SPLITS}
    assert not sets["train"] & sets["val"]
    assert not sets["train"] & sets["test"]
    assert not sets["val"] & sets["test"]


def test_original_kaggle_test_set_not_used(df):
    # every image must come from the labelled train/ folder, never from test/
    assert df["path"].str.startswith("train/").all()


def test_every_class_in_every_split(df):
    n = df["label"].nunique()
    for s in SPLITS:
        assert df.loc[df["split"] == s, "label"].nunique() == n


def test_split_is_stratified(df):
    share = (
        df.groupby(["label", "split"]).size().unstack(fill_value=0)
        .pipe(lambda t: t.div(t.sum(axis=1), axis=0))
    )
    # target 70/15/15; allow slack for small classes and duplicate fixes
    assert share["train"].between(0.55, 0.85).all()
    assert share["val"].between(0.05, 0.25).all()
    assert share["test"].between(0.05, 0.25).all()


def test_overall_split_ratio(df):
    frac = df["split"].value_counts(normalize=True)
    assert abs(frac["train"] - 0.70) < 0.02
    assert abs(frac["val"] - 0.15) < 0.02
    assert abs(frac["test"] - 0.15) < 0.02


def test_no_identical_images_across_splits(df, images_available):
    if not images_available:
        pytest.skip("images not found under data/raw/")
    split_of = dict(zip(df["path"], df["split"]))
    leaking = [
        paths
        for paths in find_duplicate_groups(df, RAW_DIR).values()
        if len({split_of[p] for p in paths}) > 1
    ]
    assert not leaking, f"identical images in different splits: {leaking[:3]}"