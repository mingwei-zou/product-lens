"""Small deterministic shape fixtures for offline tests and the UI."""

import csv
import random
from pathlib import Path

from PIL import Image, ImageDraw


def fixtures(root: Path, products=64, views=4):
    if root.exists() and any(root.iterdir()):
        raise ValueError("Use an empty directory for demo fixtures")
    root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(5)
    with (root / "manifest.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "class_id", "super_class_id", "path", "split"])
        for pid in range(products):
            body = tuple(rng.randrange(28, 180) for _ in range(3))
            accent = tuple(rng.randrange(120, 244) for _ in range(3))
            width, height = rng.randrange(34, 54), rng.randrange(76, 110)
            category = pid % 2
            band, tilt = rng.randrange(20, 52), rng.randrange(-8, 9)
            for v in range(views):
                bg = tuple(rng.randrange(215, 252) for _ in range(3))
                picture = Image.new("RGB", (192, 192), bg)
                pen = ImageDraw.Draw(picture)
                x, y = rng.randint(84, 108), rng.randint(38, 52)
                w = width - v * 2
                if category == 0:
                    pen.rounded_rectangle(
                        (x - w + 8, y + 7, x + w + 12, y + height - 15), 19, outline=body, width=9
                    )
                    pen.rounded_rectangle((x - w, y, x + w - 14, y + height), 11, fill=body)
                    pen.rectangle((x - w, y + band, x + w - 14, y + band + 11), fill=accent)
                else:
                    pen.rounded_rectangle((x - 16, y - 14, x + 16, y + 10), 3, fill=accent)
                    pen.rounded_rectangle((x - w + 11, y, x + w - 11, y + height), 23, fill=body)
                    pen.ellipse((x - 15, y + band - 4, x + 15, y + band + 12), fill=accent)
                picture = picture.rotate(tilt + 5 * v - 7, Image.Resampling.BICUBIC, fillcolor=bg)
                image_id = pid * views + v
                filename = f"sample-{image_id:04d}.png"
                picture.save(root / filename)
                writer.writerow(
                    [
                        image_id,
                        pid,
                        category,
                        filename,
                        "train" if pid < products * 0.75 else "test",
                    ]
                )
