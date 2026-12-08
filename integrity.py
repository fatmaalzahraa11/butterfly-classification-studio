"""Shared helpers for dataset integrity checks (hashing, image inspection)."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image


def sha256_file(path) -> str:
    """Exact-content hash of a file (detects byte-identical duplicates only)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_paths(paths, workers: int = 8) -> dict:
    """Return {path: sha256} for every path."""
    paths = [str(p) for p in paths]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(zip(paths, pool.map(sha256_file, paths)))


def inspect_image(path) -> dict:
    """Fully decode one image. Never raises; reports the error instead."""
    info = {"path": str(path), "ok": False}
    try:
        with Image.open(path) as image:
            image.verify()  # cheap structural check
        with Image.open(path) as image:
            image.load()  # full decode catches truncated files
            info.update(
                ok=True,
                width=image.width,
                height=image.height,
                mode=image.mode,
                format=image.format,
            )
    except Exception as error:  # noqa: BLE001
        info["error"] = f"{type(error).__name__}: {error}"
    return info


def inspect_images(paths, workers: int = 8) -> list:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(inspect_image, [str(p) for p in paths]))


def group_by_hash(hashes: dict) -> dict:
    """{hash: [paths]} keeping only hashes shared by 2+ files."""
    groups = defaultdict(list)
    for path, digest in hashes.items():
        groups[digest].append(path)
    return {h: sorted(p) for h, p in groups.items() if len(p) > 1}


def find_duplicate_groups(frame, raw_dir, workers: int = 8) -> dict:
    """Hash every image listed in `frame` (column `path`) -> duplicate groups."""
    raw_dir = Path(raw_dir)
    hashes = hash_paths([raw_dir / p for p in frame["path"]], workers)
    rel = {str(raw_dir / p): p for p in frame["path"]}
    return group_by_hash({rel[k]: v for k, v in hashes.items()})