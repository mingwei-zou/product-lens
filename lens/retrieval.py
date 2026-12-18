"""Exact ranking metrics and a separately timed approximate-neighbor experiment."""

from collections import Counter
from time import perf_counter_ns

import faiss
import numpy as np


def metrics(vectors, products):
    """Evaluate all eligible queries. Every view is both a query and a gallery item."""
    labels = np.asarray(products)
    counts = Counter(products)
    if len(vectors) != len(labels):
        raise ValueError("Expect one product label per vector")
    hits, examples = [], []
    for start in range(0, len(labels), 32):
        scores = vectors[start : start + 32] @ vectors.T
        for i, row in enumerate(scores, start):
            relevant = counts[products[i]] - 1
            if not relevant:
                continue
            # Stable ties break by catalog position, which follows image ID order.
            order = np.argsort(-row, kind="stable")
            order = order[order != i]
            ranks = np.flatnonzero(labels[order] == labels[i]) + 1
            ap = np.mean(np.arange(1, relevant + 1) / ranks)
            hits.append((ranks[0] == 1, ranks[0] <= 10, ap))
            examples.append((i, int(order[0]), int(ranks[0])))
    if not hits:
        raise ValueError("No query has another view of its product")
    r1, r10, mean_ap = np.mean(hits, axis=0)
    return {
        "recall@1": float(r1),
        "recall@10": float(r10),
        "mAP": float(mean_ap),
        "queries": len(hits),
        "singletons": len(labels) - len(hits),
    }, examples


def make_index(vectors, algorithm):
    if algorithm == "exact":
        engine = faiss.IndexFlatIP(vectors.shape[1])
    elif algorithm == "hnsw":
        engine = faiss.IndexHNSWFlat(vectors.shape[1], 16, faiss.METRIC_INNER_PRODUCT)
        engine.hnsw.efConstruction = 80
        engine.hnsw.efSearch = 32
    else:
        raise ValueError("Unknown index")
    engine.add(np.ascontiguousarray(vectors, dtype="float32"))
    return engine


def benchmark(vectors, products, repeats=5):
    """Benchmark search only. Query vectors, thread count and K are held fixed."""
    faiss.omp_set_num_threads(1)
    queries = np.random.default_rng(83).permutation(len(vectors))[:512]
    top = min(10, len(vectors) - 1)
    labels = np.asarray(products)
    counts = Counter(products)
    report = {"top_k": top, "queries": len(queries), "repeats": repeats, "threads": 1}
    neighbors = {}
    for name in ["exact", "hnsw"]:
        engine = make_index(vectors, name)
        engine.search(vectors[:20], top + 1)
        times, ranks, eligible = [], [], []
        for iteration in range(repeats):
            for i in queries:
                query = vectors[i : i + 1]
                start = perf_counter_ns()
                _, indices = engine.search(query, top + 1)
                times.append((perf_counter_ns() - start) / 1000)
                if iteration == 0:
                    ids = [j for j in indices[0] if j >= 0 and j != i][:top]
                    ranks.append(set(ids))
                    if counts[products[i]] > 1:
                        eligible.append(any(labels[j] == labels[i] for j in ids))
        neighbors[name] = ranks
        report[name] = {
            "bytes": int(faiss.serialize_index(engine).size),
            "p50_us": float(np.percentile(times, 50)),
            "p95_us": float(np.percentile(times, 95)),
            "recall@k": float(np.mean(eligible)) if eligible else None,
        }
    report["top_k_overlap"] = float(
        np.mean([len(a & b) / top for a, b in zip(neighbors["exact"], neighbors["hnsw"])])
    )
    return report


def category_report(items, ranks):
    """Slice query hits by superclass while retaining the full gallery for each query."""
    groups = {}
    for index, _, first_relevant in ranks:
        category = str(items[index].super_class_id)
        groups.setdefault(category, []).append(first_relevant)
    return {
        category: {
            "queries": len(group),
            "recall@1": float(np.mean(np.asarray(group) == 1)),
            "recall@10": float(np.mean(np.asarray(group) <= 10)),
            "median_first_match": float(np.median(group)),
        }
        for category, group in groups.items()
    }
