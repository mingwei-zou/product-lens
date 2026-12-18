"""Use one immutable bundle for the model and both FAISS indexes."""

from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import faiss
import torch

from .data import Item, read_image
from .model import backbone, head_for, preprocess, project
from .retrieval import make_index


class Gallery:
    def __init__(self, run_dir: Path, data_root: Path, threads: int = 2):
        state = torch.load(run_dir / "gallery.pt", map_location="cpu", weights_only=True)
        self.version = state["version"]
        self.model_name = state["name"]
        self.metrics = state["test"]
        self.root, self.threads = data_root, threads
        self.transform = preprocess(state["size"])
        torch.set_num_threads(threads)
        self.net = backbone(False)
        self.net.load_state_dict(state["net"])
        self.head = head_for(state["head"])
        self.records = [Item(**x) for x in state["items"]]
        self.by_id = {x.image_id: x for x in self.records}
        self.items = [self.public(x) for x in self.records]
        faiss.omp_set_num_threads(1)
        self.indexes = {
            key: make_index(state["vectors"].numpy(), key) for key in ("exact", "hnsw")
        }

    @staticmethod
    def public(item):
        return {k: v for k, v in asdict(item).items() if k != "path"}

    def image(self, image_id):
        return read_image(self.root, self.by_id[image_id])

    @torch.inference_mode()
    def search(self, image, k, index, exclude=None):
        faiss.omp_set_num_threads(1)
        start = perf_counter()
        x = self.transform(image.convert("RGB")).unsqueeze(0)
        z = project(self.net(x), self.head).numpy()
        encoded = perf_counter()
        scores, ranks = self.indexes[index].search(z, min(len(self.records), k + 1))
        elapsed = perf_counter() - encoded
        results = [
            dict(self.items[i], score=float(s))
            for i, s in zip(ranks[0], scores[0])
            if i >= 0 and self.records[i].image_id != exclude
        ]
        return {
            "results": results[:k],
            "encode_ms": (encoded - start) * 1000,
            "search_ms": elapsed * 1000,
        }
