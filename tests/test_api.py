from io import BytesIO
from typing import ClassVar

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from lens import api


class MockGallery:
    version = "fixture-v1"
    model_name = "fixture"
    metrics: ClassVar = {"recall@1": 0.5}
    items: ClassVar = [
        {"image_id": i, "class_id": i // 2, "path": "private.jpg"} for i in range(4)
    ]

    def __init__(self, run, data, threads):
        assert threads > 0

    def image(self, image_id):
        return Image.new("RGB", (4, 3), "teal")

    def search(self, image, k, index, exclude):
        assert image.mode == "RGB"
        hits = [dict(row, score=0.84) for row in self.items if row["image_id"] != exclude]
        return {"results": hits[:k], "encode_ms": 2, "search_ms": 1}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "Gallery", MockGallery)
    with TestClient(api.create_app(tmp_path, tmp_path)) as instance:
        yield instance


def test_gallery(client):
    assert "Product Lens" in client.get("/").text
    assert client.get("/gallery").json()["examples"] == [0, 2]
    assert client.get("/thumb/0").headers["content-type"] == "image/jpeg"
    resp = client.get("/search/0?index=hnsw&k=2")
    assert "private.jpg" not in resp.text
    data = resp.json()
    assert (data["version"], data["index"]) == ("fixture-v1", "hnsw")
    assert [x["image_id"] for x in data["results"]] == [1, 2]
    assert [x["same_product"] for x in data["results"]] == [True, False]
    assert client.get("/thumb/9").status_code == 404
    assert client.get("/search/9").status_code == 404
    assert client.get("/search/1?k=0").status_code == 422
    assert client.get("/search/1?index=unknown").status_code == 422


def test_upload(client, monkeypatch):
    raw = BytesIO()
    Image.new("L", (4, 5)).save(raw, "PNG")
    files = {"file": ("x.png", raw.getvalue(), "image/png")}
    data = client.post("/search?k=1", files=files).json()
    assert data["index"] == "exact" and data["query_id"] is None
    assert data["results"][0]["same_product"] is None
    assert client.post("/search", files={"file": b"invalid"}).status_code == 415
    monkeypatch.setattr(api, "MAX_PIXELS", 10)
    assert client.post("/search", files=files).status_code == 413
    monkeypatch.setattr(api, "MAX_BYTES", 1)
    assert client.post("/search", files={"file": b"invalid"}).status_code == 413
