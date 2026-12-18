"""Measure HTTP latency with repeated JPEG uploads from the local gallery."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import httpx
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 4])
    args = parser.parse_args()
    if min(args.requests, *args.workers) < 1:
        parser.error("Counts must be positive")
    with httpx.Client(base_url=args.url, timeout=60, trust_env=False) as client:
        meta = client.get("/gallery").raise_for_status().json()
        images = [client.get(f"/thumb/{i}").raise_for_status().content for i in meta["examples"]]

        def request(i):
            files = {"file": ("sample.jpg", images[i % len(images)], "image/jpeg")}
            start = perf_counter()
            result = client.post("/search", params={"index": index}, files=files)
            payload = result.raise_for_status().json()
            if payload["version"] != meta["version"] or not payload["results"]:
                raise ValueError("Gallery changed or search returned no results")
            return 1000 * (perf_counter() - start)

        for index in ("exact", "hnsw"):
            for workers in args.workers:
                with ThreadPoolExecutor(workers) as pool:
                    list(pool.map(request, range(max(5, workers))))
                    start = perf_counter()
                    latencies = list(pool.map(request, range(args.requests)))
                    elapsed = perf_counter() - start
                    print(
                        json.dumps(
                            {
                                "model": meta["model"],
                                "version": meta["version"],
                                "index": index,
                                "workers": workers,
                                "requests": args.requests,
                                "p50_ms": round(float(np.median(latencies)), 2),
                                "p95_ms": round(float(np.percentile(latencies, 95)), 2),
                                "requests_per_second": round(args.requests / elapsed, 2),
                            }
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
