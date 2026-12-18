"""The gallery compares top-one decisions and never retrieves the query itself."""

import json
from collections import Counter

import numpy as np
import pytest
import torch
from PIL import Image

from lens.data import Item
from scripts.compare_gallery import build, rankings, render, sample, transitions


def example():
    # The first pair is closer together before the change, the second pair after.
    items = [Item(i, i // 2, i // 2, f"photo-{i}.png") for i in range(5)]
    angles = np.array([0, 0.05, 0.25, 0.9, 3.2])
    before = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    after = before[[3, 2, 1, 0, 4]]
    return items, before, after


def test_top_one_changes_and_singleton():
    items, before, after = example()
    counts, changes = transitions(items, before, after)
    assert counts == Counter({"Both correct": 2, "Lost": 1, "Recovered": 1})
    assert changes["Lost"][0][0][:2] == (1, 1)
    assert changes["Recovered"][0][0][:2] == (2, 3)
    rows = list(rankings(before, [i.class_id for i in items]))
    assert len(rows) == 4
    for q, _, top in rows:
        assert len(top) == 3
        assert q not in [j for j, _ in top]
        assert [s for _, s in top] == sorted((s for _, s in top), reverse=True)


def test_static_report_contains_only_embedded_thumbnails(tmp_path):
    items, before, after = example()
    counts, cases = transitions(items, before, after)
    for item in items:
        Image.new("RGB", (16, 12), "gray").save(tmp_path / item.path)
    page = render(tmp_path, items, counts, cases, "A < B", 4)
    assert page.count('<article class="cases">') == 2
    assert page.count("data:image/jpeg;base64,") == 14
    assert page.count(" cosine</span>") == 12
    assert 'class="hit"' in page and "First match #3" in page
    assert "A &lt; B" in page
    assert "photo-0.png" not in page and "https://" not in page
    assert str(tmp_path) not in page


def test_distinct_products_and_identical_rankings():
    items, before, _ = example()
    rows = list(rankings(before, [i.class_id for i in items]))
    selected = sample(list(zip(rows, rows)), items, 10)
    assert len(selected) == 2
    counts, cases = transitions(items, before, before)
    assert counts == Counter({"Both correct": 3, "Both missed": 1})
    assert cases == {"Lost": [], "Recovered": []}


def test_mismatched_versions_fail_before_loading_images(tmp_path):
    (tmp_path / "metrics.json").write_text(json.dumps({"version": "a"}))
    torch.save({"version": "b"}, tmp_path / "gallery.pt")
    with pytest.raises(ValueError, match="different versions"):
        build(tmp_path, tmp_path)
