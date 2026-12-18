import csv

import numpy as np
import pytest
import torch

from lens.data import Item, image_path, load_data
from lens.demo import fixtures
from lens.experiment import run
from lens.model import negatives, paired_batches
from lens.retrieval import benchmark, make_index, metrics
from lens.service import Gallery


def test_self_exclusion_and_map():
    # A1 ranks B before A2, A2 ranks A1 first. B is an eligible distractor only.
    vectors = np.array([[1.0, 0], [0.6, 0.8], [0.8, -0.6]], dtype="float32")
    scores, ranks = metrics(vectors, [10, 10, 11])
    assert [row[-1] for row in ranks] == [2, 1]
    assert scores == {
        "queries": 2,
        "singletons": 1,
        "recall@1": 0.5,
        "recall@10": 1.0,
        "mAP": 0.75,
    }
    with pytest.raises(ValueError, match="another view"):
        metrics(vectors, [10, 11, 12])


def test_indexes_match_brute_force():
    x = np.random.default_rng(12).normal(size=(64, 32)).astype("float32")
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    actual = make_index(x, "exact").search(x, 6)[1]
    np.testing.assert_array_equal(actual, np.argsort(-(x @ x.T))[:, :6])
    report = benchmark(x, (np.arange(64) // 2).tolist(), repeats=1)
    assert 0.9 < report["top_k_overlap"] <= 1
    assert report["exact"]["p95_us"] > 0


def test_identity_batches_and_mining():
    items = [Item(i, i // 3, i // 6, "") for i in range(12)]
    (ids,) = paired_batches(items, 31)
    labels = torch.tensor([items[i].class_id for i in ids])
    categories = labels // 2
    assert torch.equal(labels[::2], labels[1::2])
    assert ids.unique().numel() == len(ids)
    for hard in (True, False):
        mined = negatives(torch.eye(len(ids)), categories, hard, torch.Generator())
        assert torch.all(labels[mined] != labels)
        if hard:
            assert torch.all(categories[mined] == categories)


def test_leaks_and_paths(tmp_path):
    fixtures(tmp_path, products=16, views=3)
    manifest = tmp_path / "manifest.csv"
    with manifest.open() as f:
        rows = list(csv.reader(f))
    rows[-1][-1] = "train"
    with manifest.open("w", newline="") as f:
        csv.writer(f).writerows(rows)
    with pytest.raises(ValueError, match="multiple splits"):
        load_data(tmp_path)
    with pytest.raises(ValueError, match="outside"):
        image_path(tmp_path, "../private")


def test_sop_files_and_duplicate_content(tmp_path):
    fixtures(tmp_path, products=16, views=3)
    with (tmp_path / "manifest.csv").open() as f:
        rows = list(csv.reader(f))
    (tmp_path / "manifest.csv").unlink()
    for part in ("train", "test"):
        text = [" ".join(rows[0][:-1])] + [" ".join(r[:-1]) for r in rows if r[-1] == part]
        (tmp_path / f"Ebay_{part}.txt").write_text("\n".join(text))
    first = tmp_path / rows[1][-2]
    (tmp_path / rows[2][-2]).write_bytes(first.read_bytes())
    assert load_data(tmp_path)[1]["duplicate_views_removed"] == 1
    (tmp_path / rows[-1][-2]).write_bytes(first.read_bytes())
    with pytest.raises(ValueError, match="different products"):
        load_data(tmp_path)


def test_train_to_search_offline(tmp_path):
    data, out = tmp_path / "data", tmp_path / "run"
    fixtures(data, products=16, views=3)
    report = run(
        data, out, epochs=1, seeds=[8], size=48, threads=1, tune_layer4=True, pretrained=False
    )
    assert set(report["test_mean"]) == {"frozen", "random", "hard", "layer4"}
    gallery = Gallery(out, data, threads=1)
    assert gallery.version == report["version"]
    image_id = gallery.items[0]["image_id"]
    image = gallery.image(image_id)
    for index in ("exact", "hnsw"):
        response = gallery.search(image, k=3, index=index, exclude=image_id)
        assert len(response["results"]) == 3
        assert image_id not in [x["image_id"] for x in response["results"]]
        assert all("path" not in x for x in response["results"])
    assert gallery.search(image, k=1, index="exact")["results"][0]["image_id"] == image_id
