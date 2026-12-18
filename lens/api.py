"""Local image search. The gallery is loaded once per server process."""

import os
from collections import Counter
from contextlib import asynccontextmanager
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from time import perf_counter
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps

from .service import Gallery

MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 12_000_000
Index = Literal["exact", "hnsw"]


def decode(raw: bytes) -> Image.Image:
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "Maximum upload size is 8 MiB.")
    try:
        with Image.open(BytesIO(raw), formats=("JPEG", "PNG", "WEBP")) as image:
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(413, "Maximum image size is 12 megapixels.")
            if getattr(image, "is_animated", False):
                raise HTTPException(415, "Upload a single still image.")
            image.verify()
        with Image.open(BytesIO(raw)) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Image exceeds the pixel limit.") from exc
    except (OSError, ValueError, SyntaxError, EOFError) as exc:
        raise HTTPException(415, "Upload a valid JPEG, PNG or WebP image.") from exc


def create_app(run_dir: Path | None = None, data_root: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        nonlocal gallery, labels
        gallery = Gallery(
            run_dir or Path(os.getenv("LENS_RUN", "runs/demo")),
            data_root or Path(os.getenv("LENS_DATA", "data/demo")),
            threads=int(os.getenv("LENS_THREADS", "2")),
        )
        labels = {item["image_id"]: item["class_id"] for item in gallery.items}
        thumbnail.cache_clear()
        yield

    gallery = None
    labels = {}
    app = FastAPI(title="Product Lens", lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(Path(__file__).with_name("index.html"))

    @app.get("/gallery")
    def examples():
        counts = Counter(labels.values())
        # Spread example queries across the gallery, preferring multi-view IDs.
        first = {}
        for key, label in labels.items():
            if counts[label] > 1:
                first.setdefault(label, key)
        ids = list(first.values()) or list(labels)
        n = min(12, len(ids))
        return {
            "model": gallery.model_name,
            "version": gallery.version,
            "metrics": gallery.metrics,
            "size": len(labels),
            "examples": [ids[i * len(ids) // n] for i in range(n)],
        }

    def source(image_id):
        if image_id not in labels:
            raise HTTPException(404, "Unknown gallery image.")
        return gallery.image(image_id)

    @lru_cache(maxsize=128)
    def thumbnail(image_id):
        image = source(image_id).convert("RGB")
        image.thumbnail((384, 384))
        stream = BytesIO()
        image.save(stream, "JPEG", quality=88)
        return stream.getvalue()

    @app.get("/thumb/{image_id}")
    def thumb(image_id: int):
        return Response(thumbnail(image_id), media_type="image/jpeg")

    def run(image, k, index, start, exclude=None):
        decode_ms = (perf_counter() - start) * 1000
        out = gallery.search(image, k=k, index=index, exclude=exclude)
        hits = []
        for item in out["results"]:
            hit = {key: item[key] for key in ("image_id", "class_id", "score")}
            hit["same_product"] = None if exclude is None else labels[exclude] == hit["class_id"]
            hits.append(hit)
        return {
            "results": hits,
            "query_id": exclude,
            "index": index,
            "model": gallery.model_name,
            "version": gallery.version,
            "decode_ms": decode_ms,
            "encode_ms": out["encode_ms"],
            "search_ms": out["search_ms"],
            "total_ms": (perf_counter() - start) * 1000,
        }

    @app.get("/search/{image_id}")
    def from_gallery(image_id: int, index: Index = "exact", k: int = Query(10, ge=1, le=50)):
        """Search by image ID, excluding the query itself."""
        start = perf_counter()
        return run(source(image_id), k, index, start, image_id)

    @app.post("/search")
    def upload(file: UploadFile, index: Index = "exact", k: int = Query(10, ge=1, le=50)):
        """Search by uploaded image. Results have no known relevance labels."""
        start = perf_counter()
        image = decode(file.file.read(MAX_BYTES + 1))
        return run(image, k, index, start)

    return app


app = create_app()
