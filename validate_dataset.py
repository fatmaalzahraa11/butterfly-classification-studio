"""Validate the dataset: splits.csv structure, missing/corrupted images,
byte-identical duplicates (within and across splits), class coverage, sizes.

Exit code 0 = all checks passed, 1 = at least one error.
Writes reports/data_validation.json and reports/data_validation.md.

Run from the project root:
    python -m src.data.validate_dataset
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from src.data.integrity import find_duplicate_groups, inspect_images

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VALID_SPLITS = {"train", "val", "test"}


def validate(splits_path, raw_dir, workers=8, check_images=True):
    """Return (errors, warnings, stats)."""
    errors, warnings, stats = [], [], {}
    splits_path, raw_dir = Path(splits_path), Path(raw_dir)

    if not splits_path.is_file():
        return [f"splits file not found: {splits_path}"], warnings, stats
    df = pd.read_csv(splits_path)

    # ---- structure
    missing_cols = {"path", "label", "split"} - set(df.columns)
    if missing_cols:
        return [f"missing columns: {sorted(missing_cols)}"], warnings, stats
    if df[["path", "label", "split"]].isnull().any().any():
        errors.append("splits.csv contains null values")
    bad_splits = set(df["split"].unique()) - VALID_SPLITS
    if bad_splits:
        errors.append(f"unknown split names: {sorted(bad_splits)}")
    if df["path"].duplicated().any():
        errors.append(f"{int(df['path'].duplicated().sum())} duplicated paths in splits.csv")
    if df["path"].str.contains(r"(?:^|/)test/", regex=True).any():
        errors.append("a path points into the original Kaggle test folder (must not be used)")

    stats["num_images"] = int(len(df))
    stats["split_counts"] = df["split"].value_counts().to_dict()
    stats["num_classes"] = int(df["label"].nunique())

    # ---- class coverage / balance
    per_split = df.groupby("split")["label"].nunique().to_dict()
    if set(per_split.values()) != {stats["num_classes"]}:
        errors.append(f"not every class appears in every split: {per_split}")
    counts = df["label"].value_counts()
    stats["class_count_min"] = int(counts.min())
    stats["class_count_max"] = int(counts.max())
    stats["imbalance_ratio_max_over_min"] = round(float(counts.max() / counts.min()), 2)
    stats["smallest_classes"] = counts.tail(5).to_dict()
    stats["largest_classes"] = counts.head(5).to_dict()

    # ---- files
    missing = [p for p in df["path"] if not (raw_dir / p).is_file()]
    stats["missing_images"] = len(missing)
    if missing:
        errors.append(f"{len(missing)} images missing on disk, e.g. {missing[:3]}")
        return errors, warnings, stats

    if not check_images:
        return errors, warnings, stats

    # ---- corruption + sizes
    infos = inspect_images([raw_dir / p for p in df["path"]], workers)
    bad = [i for i in infos if not i["ok"]]
    stats["corrupted_images"] = len(bad)
    stats["corrupted_list"] = [{"path": i["path"], "error": i["error"]} for i in bad[:20]]
    if bad:
        errors.append(f"{len(bad)} corrupted/unreadable images, e.g. {bad[0]['path']}")
    good = [i for i in infos if i["ok"]]
    if good:
        sizes = Counter((i["width"], i["height"]) for i in good)
        widths = [i["width"] for i in good]
        heights = [i["height"] for i in good]
        stats["image_size"] = {
            "unique_sizes": len(sizes),
            "most_common": [[f"{w}x{h}", n] for (w, h), n in sizes.most_common(5)],
            "width_min_max": [min(widths), max(widths)],
            "height_min_max": [min(heights), max(heights)],
            "non_square": sum(1 for i in good if i["width"] != i["height"]),
            "modes": dict(Counter(i["mode"] for i in good)),
            "formats": dict(Counter(i["format"] for i in good)),
        }
        if stats["image_size"]["modes"].keys() - {"RGB"}:
            warnings.append(
                f"non-RGB images present {stats['image_size']['modes']} "
                "(loader converts to RGB, so this is fine)"
            )

    # ---- duplicates (exact bytes)
    groups = find_duplicate_groups(df, raw_dir, workers)
    split_of = dict(zip(df["path"], df["split"]))
    cross, within = [], []
    for digest, paths in groups.items():
        splits_in_group = sorted({split_of[p] for p in paths})
        entry = {"sha256": digest[:16], "files": paths, "splits": splits_in_group}
        (cross if len(splits_in_group) > 1 else within).append(entry)
    stats["duplicate_groups_within_split"] = within
    stats["duplicate_groups_cross_split"] = cross
    if cross:
        errors.append(f"{len(cross)} duplicate groups leak across splits")
    if within:
        warnings.append(f"{len(within)} duplicate groups inside a single split (harmless)")
    warnings.append("near-duplicates (resized/re-encoded copies) are NOT detected by SHA-256")

    return errors, warnings, stats


def write_reports(errors, warnings, stats, reports_dir):
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    payload = {"passed": not errors, "errors": errors, "warnings": warnings, "stats": stats}
    (reports_dir / "data_validation.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    lines = ["# Data validation report (auto-generated)", ""]
    lines.append(f"**Result:** {'PASSED' if not errors else 'FAILED'}")
    lines += ["", "## Errors"] + ([f"- {e}" for e in errors] or ["- none"])
    lines += ["", "## Warnings"] + ([f"- {w}" for w in warnings] or ["- none"])
    lines += ["", "## Numbers", "", "```json",
              json.dumps(stats, indent=2, ensure_ascii=False), "```", ""]
    (reports_dir / "data_validation.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validate the butterfly dataset")
    parser.add_argument("--splits", type=Path, default=PROJECT_ROOT / "data" / "splits.csv")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--reports-dir", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-images", action="store_true",
                        help="only check splits.csv + file existence")
    args = parser.parse_args(argv)

    print("Validating dataset...")
    errors, warnings, stats = validate(
        args.splits, args.raw_dir, args.workers, not args.skip_images
    )
    write_reports(errors, warnings, stats, args.reports_dir)

    print(json.dumps({k: v for k, v in stats.items()
                      if k in ("num_images", "split_counts", "num_classes",
                               "corrupted_images", "missing_images")}, indent=2))
    for w in warnings:
        print("WARNING:", w)
    for e in errors:
        print("ERROR:", e, file=sys.stderr)
    print("Dataset validation", "FAILED" if errors else "passed successfully")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())