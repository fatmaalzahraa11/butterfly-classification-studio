"""Create data/splits.csv: stratified 70/15/15 split of the ORIGINAL training set,
with byte-identical duplicates kept inside a single split (no leakage).

The original Kaggle test set (data/raw/test/) is never read or used.

By default the result goes to data/splits_regenerated.csv so the current
data/splits.csv is NOT overwritten by accident. Use --out data/splits.csv
to overwrite deliberately. --compare prints how many rows differ from a file.

Run from the project root:
    python -m src.data.make_splits --compare data/splits.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.integrity import find_duplicate_groups

TIE_PRIORITY = {"train": 0, "test": 1, "val": 2}


def initial_split(frame, seed, val_size, test_size):
    holdout = val_size + test_size
    train_df, temp_df = train_test_split(
        frame, test_size=holdout, stratify=frame["label"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=test_size / holdout,
        stratify=temp_df["label"],
        random_state=seed,
    )
    out = pd.concat(
        [
            train_df.assign(split="train"),
            val_df.assign(split="val"),
            test_df.assign(split="test"),
        ]
    )
    return out[["path", "label", "split"]].reset_index(drop=True)


def resolve_duplicates(splits, groups):
    """Move each cross-split duplicate group wholly into one split."""
    splits = splits.copy()
    split_of = dict(zip(splits["path"], splits["split"]))
    moves = []
    for paths in groups.values():
        counts = {}
        for p in paths:
            counts[split_of[p]] = counts.get(split_of[p], 0) + 1
        if len(counts) == 1:
            continue  # all in one split: harmless
        target = sorted(counts, key=lambda s: (-counts[s], TIE_PRIORITY[s]))[0]
        for p in paths:
            if split_of[p] != target:
                moves.append((p, split_of[p], target))
                split_of[p] = target
    splits["split"] = splits["path"].map(split_of)
    return splits, moves


def build_splits(raw_dir, seed=42, val_size=0.15, test_size=0.15, dedup=True):
    raw_dir = Path(raw_dir)
    labels = pd.read_csv(raw_dir / "Training_set.csv")
    labels["path"] = "train/" + labels["filename"]
    splits = initial_split(labels, seed, val_size, test_size)

    moves = []
    if dedup:
        groups = find_duplicate_groups(splits, raw_dir)
        splits, moves = resolve_duplicates(splits, groups)
        after = find_duplicate_groups(splits, raw_dir)
        lookup = splits.set_index("path")["split"]
        for paths in after.values():
            if len({lookup[p] for p in paths}) > 1:
                raise RuntimeError("Duplicate leakage still present after fix")
    return splits, moves


def main(argv=None):
    parser = argparse.ArgumentParser(description="Create stratified splits.csv")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/splits_regenerated.csv"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--skip-dedup", action="store_true",
                        help="skip SHA-256 duplicate handling (NOT recommended)")
    parser.add_argument("--compare", type=Path, default=None,
                        help="existing splits.csv to diff against")
    args = parser.parse_args(argv)

    splits, moves = build_splits(
        args.raw_dir, args.seed, args.val_size, args.test_size, not args.skip_dedup
    )

    print("Split sizes:", splits["split"].value_counts().to_dict())
    print("Classes per split:", splits.groupby("split")["label"].nunique().to_dict())
    for path, old, new in moves:
        print(f"  duplicate fix: {path}: {old} -> {new}")
    if args.skip_dedup:
        print("WARNING: duplicates were not checked.", file=sys.stderr)

    if args.compare is not None and args.compare.is_file():
        old = pd.read_csv(args.compare).set_index("path")["split"]
        new = splits.set_index("path")["split"]
        diff = (old.reindex(new.index) != new).sum()
        print(f"Rows differing from {args.compare}: {diff}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(args.out, index=False)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()