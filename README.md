# Product Lens

Find another photo of the same listing among similar bicycles, chairs and cabinets. A matching category alone earns no credit. The project trains an image embedding, compares two negative sampling strategies and serves a searchable local gallery.

**Python · PyTorch · torchvision · FAISS · FastAPI**

[Experiment results](#results) · [Try the demo](#run-the-demo) · [Reproduce on real images](#reproduce-the-experiment) · [Model code](lens/model.py)

## Results

On **6,816 real images from 1,650 Stanford Online Products listings**, choosing harder negatives raised Recall@1 from 40.53% to 45.49% at a fixed 128 dimensions. The uncompressed 512-dimensional baseline still ranked the right item first most often. For a short list of ten candidates, the compressed model recovered virtually all of the baseline's recall using one quarter of the vector storage.

| Representation | Dimensions | Validation mAP | Test Recall@1 | Test Recall@10 | Test mAP |
|---|---:|---:|---:|---:|---:|
| Frozen ResNet-18 | 512 | 0.3957 | **50.27%** | 70.89% | **0.3420** |
| Random negatives | 128 | 0.3573 | 40.53% | 67.01% | 0.2893 |
| Same-category hard negatives | 128 | **0.3991** | 45.49% | **71.25%** | 0.3300 |

Each trained row averages seeds 37, 71 and 101. The fixed baseline runs once. See [per-seed metrics and settings](reports/sop.json). These numbers describe a three-category subset. The small Recall@10 difference from the baseline may be noise.

The validation rule selected the hard-negative model at seed 37, epoch 12. For this checkpoint, the first matching photo had a median rank of **4** for bicycles, **2** for cabinets and **1** for chairs, evaluated against the same gallery. Bicycle queries are the first place to inspect false matches.

### Which photos changed?

![Top-one matches gained and lost by the selected checkpoint](reports/transitions.svg)

Across 1,862 test queries, the selected checkpoint recovered 135 top-one matches but lost 209 relative to frozen ResNet-18. The two models found the same product at rank one for 727 queries and both missed it for 791. These counts describe **one validation-selected checkpoint**, while the table above averages three seeds. The [comparison script](scripts/compare_gallery.py) recomputes the frozen baseline using the same photos and checks both hit counts against the recorded metrics.

After the real-data run below, inspect six examples in each direction. Open `runs/sop/comparison.html` locally. It embeds the query photo, each model’s three nearest neighbors, product IDs, cosine scores and the first correct rank. It is excluded from version control.

```sh
OPENBLAS_NUM_THREADS=1 python -m scripts.compare_gallery data/sop runs/sop --count 6
```

### Where did the time go?

I compared both FAISS indexes on 512 fixed queries, each repeated five times on one CPU thread after warm-up. HNSW shared **99.88%** of the exact top-ten neighbors. The exact index took 953,389 bytes and the HNSW graph plus its vectors took 1,221,442 bytes.

| Index | Search alone, p95 | HTTP p95, one client | HTTP p95, four clients |
|---|---:|---:|---:|
| Exact | 22.51 μs | 34.18 ms | 173.94 ms |
| HNSW | 20.93 μs | 32.32 ms | 211.87 ms |

The [local HTTP measurements](reports/http.jsonl) include upload, decoding, CPU inference and retrieval. Each cell represents 100 requests after warm-up using repeated JPEG thumbnails. Latencies depend on host load. At this gallery size the index takes microseconds while the request takes milliseconds. I kept exact search as the default and would profile image encoding and concurrent request scheduling before changing the index.

## Run the demo

Use Python 3.12 on Linux x86-64. The commands below generate 256 small drawings of mugs and bottles so the entire application can run without the product dataset. The first training run downloads ImageNet weights for ResNet-18 (~45 MB). Add `--offline` for a pipeline check with random weights.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m lens fixtures data/demo
python -m lens train data/demo runs/demo
python -m uvicorn lens.api:app --host 127.0.0.1 --port 8000
```

Open [the gallery](http://127.0.0.1:8000/) and switch between exact and approximate search. Pick an example to hide the query photo and highlight matching product IDs. You can also upload a JPEG, PNG or WebP. Uploads have no ground-truth ID, so returned scores represent cosine similarity only. The demo uses 64 test images in the gallery. Use the SOP run below for actual products.

```sh
curl -F 'file=@data/demo/sample-0001.png' 'http://127.0.0.1:8000/search?k=5&index=hnsw'
curl 'http://127.0.0.1:8000/gallery'
python scripts/loadtest.py --workers 1 4 --requests 100
```

The local service returns the model name, bundle version and separate decode, encoding and search timings. `GET /search/{image_id}` excludes the query itself. `POST /search` compares the upload with the entire gallery. The server accepts still images up to 8 MiB and 12 MP. Keep this demo on loopback. A public service would also need authentication, a request-body limit at the proxy and rate limiting.

## Reproduce the experiment

[Stanford Online Products](https://www.tensorflow.org/datasets/catalog/stanford_online_products) contains multiple photos of individual eBay listings. The [download script](scripts/fetch_sop.py) checks the SHA-256 of the first train and test shards of a [pinned dataset mirror](https://huggingface.co/datasets/nyris/stanford-online-products-v1/tree/24a1b9b8ec6c0b1fc4dd324f24b2d829413a6c69). It needs about 0.8 GB of downloads. Images and model weights stay local.

```sh
python -m pip install pyarrow==20.0.0
python scripts/fetch_sop.py --out data/sop
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 python -m lens train data/sop runs/sop \
  --size 160 --epochs 12 --threads 3 --seeds 37 71 101 --profile
LENS_RUN=runs/sop LENS_DATA=data/sop python -m uvicorn lens.api:app --port 8000
```

The downloader removes all exact duplicate files across the two shards, ranks candidates by a fixed SHA-256 key and keeps two to five photos per eligible listing. Each category contributes 400 training-pool IDs and 150 test IDs. A seeded, product-level split reserves 240 IDs from the training pool for validation. [The loader](lens/data.py) audits overlap with SQL and fingerprints the resulting dataset. JPEG recompression and near-duplicate images can still cause visually redundant examples.

| Partition | Products | Images | Used for |
|---|---:|---:|---|
| Train | 960 | 3,964 | Learning projection weights |
| Validation | 240 | 990 | Epoch, model family and seed selection |
| Test | 450 | 1,862 | Final ranking metrics and served gallery |

For other data, point `train` at the original SOP directory with `Ebay_train.txt` and `Ebay_test.txt`, or provide a `manifest.csv` with columns `image_id,class_id,super_class_id,path,split`. IDs must be integers. Use relative paths and `train`, `test` and optionally `val`. Resolve duplicate image bytes assigned to different IDs before importing. Full-gallery evaluation ranks every other image for each query and can be slow on the complete dataset.

### What changes between runs?

1. Resize RGB images to 160 × 160, apply ImageNet normalization, and cache 512-dimensional features from frozen ResNet-18. The baseline uses their L2-normalized vectors directly.
2. Draw 16 products per batch and two different views of each. Train a bias-free 512 → 128 projection with triplet loss (margin 0.2) and AdamW (learning rate 0.002). Each anchor's positive is the other view of the same item.
3. **Random** samples another product uniformly in the batch. **Hard** takes the most similar other product in the same category, falling back to any other product when necessary. The paired runs share initialization and minibatch order within a seed.
4. Keep each run's best validation mAP checkpoint. Select the family with highest mean validation mAP, then the best validation seed in that family. The frozen baseline can win. Only then compute test results for all candidates.
5. Embed each gallery image once. Compare exact inner product search with HNSW on the same normalized vectors. HNSW uses M=16, efConstruction=80 and efSearch=32. The encoder, image records and vectors live in one versioned `gallery.pt` bundle. The service rebuilds both indexes at startup.

Each test image queries the other 1,861 photos. Recall@K counts queries with at least one same-ID view in the top K. Mean average precision averages precision at every relevant rank per query, then averages across queries. Singleton products remain distractors but never enter the query denominator.

### Run artifacts

| Local file | Contents |
|---|---|
| `splits.json`, `metrics.json` | Image assignments, environment, data hash, model selection, accuracy and search latency |
| `history.json`, `profile.txt` | Per-epoch loss and validation curves, optional CPU operator timings for one forward pass |
| `examples.json` | Query IDs whose first correct rank improved or regressed versus the frozen baseline |
| `gallery.pt` | Self-contained encoder and test-vector bundle. Keep the original image directory for thumbnails. |

For a more expensive experiment, add `--tune-layer4` to train the last residual stage at 1e-5 with frozen BatchNorm statistics. This path is covered in the offline test. For optional local tracking, install `mlflow` and add `--mlflow-uri sqlite:///mlflow.db`. The published benchmark uses the JSON logs. The tracking integration was also checked by importing all seven runs into a fresh SQLite database.

## Docker

After training the demo on the host, mount only the resulting bundle directory and images.

```sh
docker build -t product-lens .
docker run --rm -p 127.0.0.1:8000:8000 \
  -v "$PWD/data/demo:/app/data/demo:ro" -v "$PWD/runs/demo:/app/runs/demo:ro" product-lens
```

[Tests](tests/) cover identity isolation, duplicate content, path checks, positive and negative pairing, exact ranking and self exclusion, FAISS agreement with brute force, offline training through bundle loading, and HTTP error handling. The CI workflow uses generated fixtures without downloading product photos.
