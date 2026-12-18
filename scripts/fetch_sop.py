"""Prepare the exact three-category SOP subset used in the published experiment.

Requires Python 3.11+ and pyarrow. The original images stay on the user's machine.
First run downloads ~0.8 GB. Re-running with the same cache verifies both files.
"""
import argparse
import csv
import hashlib
import shutil
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

REV = "24a1b9b8ec6c0b1fc4dd324f24b2d829413a6c69"
BASE = f"https://huggingface.co/datasets/nyris/stanford-online-products-v1/resolve/{REV}/data"
CHECKSUM = {
    "train": "8e0b9836ec26d157f97b0639506eee8b443980776187fce57a76b8007c58ba90",
    "test": "004b8bb9fed6777b293ed3a033e69d25dae2c647013033415265f47756e541f5",
}
CATEGORIES = ("bicycle", "cabinet", "chair")


def shard(cache, split):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{split}0.pq"
    source = path if path.exists() else path.with_suffix(".part")
    if source != path:
        url = f"{BASE}/{split}-00000-of-00004.parquet"
        with urllib.request.urlopen(url, timeout=180) as remote, source.open("wb") as output:
            shutil.copyfileobj(remote, output)
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CHECKSUM[split]:
            raise ValueError(f"Unexpected SHA-256 for {source}. Remove it and retry.")
    if source != path:
        source.replace(path)
    return pq.ParquetFile(path)


def rank(key):
    return hashlib.sha256(f"lens-17/{key}".encode()).digest()


def prepare(out, cache):
    out.mkdir(parents=True, exist_ok=True)
    # One source image may occur in multiple listings. Drop all copies of
    # repeated bytes globally before selecting IDs or inspecting model results.
    counts = Counter()
    catalog = defaultdict(list)
    parts = {s: shard(cache, s) for s in CHECKSUM}
    for split, part in parts.items():
        for batch in part.iter_batches(batch_size=128):
            for row in batch.to_pylist():
                digest = hashlib.sha256(row["image"]["bytes"]).digest()
                counts[digest] += 1
                key = split, row["category"], int(row["item_id"])
                catalog[key].append((row["image_path"], digest))
    chosen = {}
    for split, limit in (("train", 400), ("test", 150)):
        for group_id, category in enumerate(CATEGORIES, start=1):
            candidates = sorted((k for k in catalog if k[:2] == (split, category)), key=rank)
            n = 0
            for key in candidates:
                views = sorted((p for p, h in catalog[key] if counts[h] == 1), key=rank)
                if len(views) < 2:
                    continue
                for p in views[:5]:
                    chosen[p] = (key[2], group_id, split)
                n += 1
                if n == limit:
                    break
            if n != limit:
                raise ValueError(f"Only {n} multi-view products for {category} in {split}")
    rows = []
    images = out / "images"
    images.mkdir(exist_ok=True)
    for part in parts.values():
        for batch in part.iter_batches(batch_size=128):
            for row in batch.to_pylist():
                match = chosen.pop(row["image_path"], None)
                if match is None:
                    continue
                product, group, split = match
                image_id = len(rows) + 1
                name = f"images/{image_id:06d}.jpg"
                (out / name).write_bytes(row["image"]["bytes"])
                rows.append((image_id, product, group, name, split))
    if chosen:
        raise ValueError("Missing views during extraction")
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("image_id", "class_id", "super_class_id", "path", "split"))
        writer.writerows(rows)
    print(Counter(row[-1] for row in rows), "images")
    print(len({row[1] for row in rows}), "unique product IDs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/sop"))
    parser.add_argument("--cache", type=Path, default=Path("data/cache"))
    args = parser.parse_args()
    prepare(args.out, args.cache)

