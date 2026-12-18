"""Import Stanford Online Products (SOP) or an equivalent local manifest."""

import csv
import hashlib
import random
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps


@dataclass(frozen=True)
class Item:
    image_id: int
    class_id: int
    super_class_id: int
    path: str


def image_path(root, relative):
    path = (Path(root) / relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError(f"Path outside data directory: {relative}")
    return path


def read_image(root, item):
    with Image.open(image_path(root, item.path)) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def _records(root):
    if (root / "manifest.csv").is_file():
        with (root / "manifest.csv").open(newline="", encoding="utf-8-sig") as f:
            yield from csv.DictReader(f)
        return
    for split in ("train", "test"):
        with (root / f"Ebay_{split}.txt").open() as f:
            header = next(f).split()
            for row in f:
                if row.strip():
                    yield dict(zip(header, row.split(), strict=True), split=split)


def load_data(root: Path, split_seed=17):
    """Hold out whole product IDs. Only the official training pool can supply validation."""
    pools = {"train": [], "val": [], "test": []}
    rows = list(_records(root))
    if any(row["split"] not in pools for row in rows):
        raise ValueError("Expected train, val or test in split")
    train_ids = sorted({int(r["class_id"]) for r in rows if r["split"] == "train"})
    val_ids = set()
    if not any(r["split"] == "val" for r in rows):
        val_ids.update(random.Random(split_seed).sample(train_ids, max(2, len(train_ids) // 5)))
    seen, products, files = set(), {}, set()
    for row in rows:
        item = Item(
            int(row["image_id"]), int(row["class_id"]), int(row["super_class_id"]), row["path"]
        )
        if item.image_id in seen:
            raise ValueError(f"Repeated image ID {item.image_id}")
        seen.add(item.image_id)
        if item.class_id in products and products[item.class_id] != item.super_class_id:
            raise ValueError(f"Inconsistent superclass for product {item.class_id}")
        products[item.class_id] = item.super_class_id
        path = image_path(root, item.path)
        if path in files:
            raise ValueError(f"Duplicate path: {item.path}")
        files.add(path)
        split = "val" if row["split"] == "train" and item.class_id in val_ids else row["split"]
        pools[split].append(item)

    # Detect leakage before touching image contents. Save deterministic partition order.
    for split, items in pools.items():
        items.sort(key=lambda x: x.image_id)
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE catalog (product INTEGER, split TEXT)")
        db.executemany(
            "INSERT INTO catalog VALUES (?, ?)",
            ((x.class_id, s) for s, group in pools.items() for x in group),
        )
        leak = db.execute(
            "SELECT product FROM catalog GROUP BY product HAVING COUNT(DISTINCT split)>1 LIMIT 1"
        ).fetchone()
        if leak:
            raise ValueError(f"Product {leak[0]} appears in multiple splits")

    # Byte-identical views are useless as evidence of cross-view retrieval.
    # Refuse duplicates across product IDs and discard copies inside a product.
    fingerprint, owners, discarded = hashlib.sha256(), {}, 0
    for split, items in pools.items():
        keep = []
        for item in items:
            path = image_path(root, item.path)
            with path.open("rb") as f:
                sha = hashlib.file_digest(f, "sha256").hexdigest()
            if sha in owners:
                if owners[sha] != item.class_id:
                    raise ValueError(f"Identical image for different products: {item.path}")
                discarded += 1
                continue
            owners[sha] = item.class_id
            fingerprint.update(f"{split}|{item}|{sha}\n".encode())
            keep.append(item)
        pools[split] = keep
        if len({x.class_id for x in keep}) < 2:
            raise ValueError(f"Need two products or more in {split}")
    return pools, {
        "data_sha256": fingerprint.hexdigest(),
        "duplicate_views_removed": discarded,
        "split_seed": split_seed,
        "splits": {
            s: {"images": len(g), "products": len({x.class_id for x in g})}
            for s, g in pools.items()
        },
    }
