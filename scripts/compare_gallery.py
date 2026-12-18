"""Render a self-contained, local error gallery from a completed Product Lens run."""

import argparse
import base64
import io
import json
from collections import Counter, defaultdict
from html import escape
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from lens.data import Item, load_data, read_image
from lens.model import Images, backbone, encode, project


def rankings(vectors, labels):
    """Store the first three hits and first true match. Work in bounded query blocks."""
    labels = np.asarray(labels)
    if len(vectors) != len(labels):
        raise ValueError("Expected one vector per image")
    for start in range(0, len(labels), 32):
        matrix = vectors[start : start + 32] @ vectors.T
        for i, row in enumerate(matrix, start):
            order = np.argsort(-row, kind="stable")
            order = order[order != i]
            correct = np.flatnonzero(labels[order] == labels[i])
            if not len(correct):
                continue
            first = int(correct[0]) + 1
            yield i, first, [(int(j), float(row[j])) for j in order[:3]]


def transitions(items, baseline, selected):
    """Count all eligible queries. Changes are defined strictly at rank one."""
    labels = [item.class_id for item in items]
    counts = Counter()
    changes = {"Recovered": [], "Lost": []}
    for old, new in zip(rankings(baseline, labels), rankings(selected, labels), strict=True):
        before, after = old[1] == 1, new[1] == 1
        if before == after:
            counts["Both correct" if before else "Both missed"] += 1
        else:
            key = "Recovered" if after else "Lost"
            counts[key] += 1
            changes[key].append((old, new))
    if not counts:
        raise ValueError("No eligible queries")
    return counts, changes


def sample(cases, items, limit):
    """Rotate categories and use each query product at most once per section."""
    groups, used = defaultdict(list), set()
    for old, new in cases:
        item = items[old[0]]
        if item.class_id not in used:
            groups[item.super_class_id].append((old, new))
            used.add(item.class_id)
    shown = []
    for depth in range(max(map(len, groups.values()), default=0)):
        for key in sorted(groups):
            if depth < len(groups[key]):
                shown.append(groups[key][depth])
                if len(shown) == limit:
                    return shown
    return shown


STYLE = """
*{box-sizing:border-box} body{margin:auto;padding:26px 3vw 44px;max-width:1390px;
font:15px/1.5 system-ui,sans-serif;color:#182f42;background:#fafaf7}
header,footer{border-block:1px solid #ccd8d4;padding:14px 0} header{border-top:4px solid #166559}
header b{font-size:13px;text-transform:uppercase;letter-spacing:1px;color:#136355}
h1{font-size:clamp(25px,3.6vw,44px);line-height:1.13;letter-spacing:-.04em;margin:18px 0 10px}
h2{font-size:22px;margin:32px 0 0} h3{font-size:15px;margin:0 0 8px}
p{color:#516174;margin:6px 0 14px}a{color:#146550;text-underline-offset:3px;margin-right:24px}
.summary,.cases,.grid{display:grid;gap:12px}.summary{grid-template-columns:repeat(4,1fr);margin:20px 0}
.summary div{border-left:3px solid #8b9ca9;padding-left:12px}
.summary strong{display:block;font-size:26px;font-variant-numeric:tabular-nums}
.cases{grid-template-columns:1.1fr 3fr 3fr;gap:24px;padding:22px 0;border-top:1px solid #d7e1dd}
.grid{grid-template-columns:repeat(3,minmax(0,1fr))}figure{background:#fff;margin:0;min-width:0;
border:1px solid #d9e2e4;border-radius:8px;overflow:hidden}
img{display:block;width:100%;object-fit:contain;aspect-ratio:1}
figcaption{padding:7px;font-variant-numeric:tabular-nums;font-size:12px;overflow-wrap:anywhere}
figcaption span{display:block;color:#4e6273}
.hit{border-color:#148061}.hit figcaption{background:#e2f4e9;color:#085b49}
aside{min-width:0}.mark{font-weight:500;color:#536675}
@media(max-width:880px){.cases{grid-template-columns:1fr;gap:16px}aside{max-width:170px}
.summary{grid-template-columns:1fr 1fr}.grid{gap:6px}figcaption{padding:5px;font-size:11px}}
@media print{.cases{break-inside:avoid}a{display:none}}
"""


def render(root, items, counts, changes, description, limit):
    def tile(idx, rank=None, score=None, query=None):
        item = items[idx]
        image = read_image(root, item)
        image.thumbnail((280, 280), Image.Resampling.LANCZOS)
        stream = io.BytesIO()
        image.save(stream, format="JPEG", quality=82)
        src = base64.b64encode(stream.getvalue()).decode("ascii")
        match = query is not None and item.class_id == items[query].class_id
        label = "Query" if rank is None else f"#{rank} · " + ("Match" if match else "Other")
        similarity = "" if score is None else f"<span>{score:.4f} cosine</span>"
        return (
            f'<figure class="{"hit" if match else "photo"}">'
            f'<img src="data:image/jpeg;base64,{src}" alt="Image {item.image_id}">'
            f"<figcaption><b>{label}</b><span>ID {item.class_id}</span>"
            f"<span>Photo {item.image_id}</span>{similarity}</figcaption></figure>"
        )

    def panel(title, ranking):
        q, rank, neighbors = ranking
        tiles = "".join(tile(i, n, s, q) for n, (i, s) in enumerate(neighbors, 1))
        return (
            f'<div><h3>{title} <span class="mark"> · First match #{rank}</span></h3>'
            f'<div class="grid">{tiles}</div></div>'
        )

    total = sum(counts.values())
    old_hits = counts["Both correct"] + counts["Lost"]
    new_hits = counts["Both correct"] + counts["Recovered"]
    stats = "".join(
        f"<div>{name}<strong>{counts[name]:,}</strong></div>"
        for name in ("Both correct", "Recovered", "Lost", "Both missed")
    )
    parts = [
        f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
        <meta name="viewport" content="width=device-width,initial-scale=1">
        <title>Product Lens · Retrieval review</title><style>{STYLE}</style></head>
        <body id="top"><header><b>Product Lens / Retrieval review</b>
        <h1>Which products changed at rank one?</h1>
        <p>{escape(description)}</p>
        <div class="summary">{stats}</div>
        <p>Recall@1 across {total:,} eligible photos moved from <b>{old_hits / total:.2%}</b>
        to <b>{new_hits / total:.2%}</b>. Each query searches every other gallery photo.
        Singleton products remain distractors. Green cards share the query’s product ID.</p>
        <a href="#Recovered">Newly correct</a><a href="#Lost">Newly wrong</a></header>"""
    ]
    for key, meaning in (("Recovered", "Newly correct"), ("Lost", "Newly wrong")):
        chosen = sample(changes[key], items, limit)
        parts.append(
            f'<h2 id="{key}">{meaning}</h2>'
            f"<p>Showing {len(chosen)} of {counts[key]:,} queries. "
            "Examples rotate categories in image ID order, with one query per product.</p>"
        )
        for old, new in chosen:
            parts.append(
                f'<article class="cases"><aside><h3>Query {items[old[0]].image_id}</h3>'
                f"{tile(old[0])}</aside>{panel('Frozen ResNet-18', old)}"
                f"{panel('Selected checkpoint', new)}</article>"
            )
    parts.append(
        '<footer><a href="#top">Back to top</a>Top three by exact cosine similarity. '
        "First-match ranks cover the full gallery. Keep this file local because it "
        "contains thumbnails of dataset images.</footer></body></html>"
    )
    return "".join(parts)


def build(data, run, limit=4):
    if limit < 1:
        raise ValueError("Choose at least one case per section")
    info = json.loads((run / "metrics.json").read_text())
    state = torch.load(run / "gallery.pt", map_location="cpu", weights_only=True)
    if state["version"] != info["version"]:
        raise ValueError("Gallery and metrics have different versions")
    items = [Item(**row) for row in state["items"]]
    pools, audit = load_data(data, info["split_seed"])
    if pools["test"] != items or audit["data_sha256"] != info["data_sha256"]:
        raise ValueError("Dataset does not match the recorded experiment")
    config = info["config"]
    torch.set_num_threads(config["threads"])
    torch.manual_seed(17)
    # Recreate the original baseline even if the served bundle contains a tuned layer 4.
    net = backbone(config["pretrained"])
    vectors = project(encode(net, Images(data, items, state["size"]))).numpy()
    counts, cases = transitions(items, vectors, state["vectors"].numpy())
    baseline = next(m for m in info["models"] if m["name"] == "frozen")
    for name, expected in [("Lost", baseline["test"]), ("Recovered", state["test"])]:
        hits = counts["Both correct"] + counts[name]
        if sum(counts.values()) != expected["queries"] or hits != round(
            expected["recall@1"] * expected["queries"]
        ):
            raise ValueError("Rank-one counts differ from the recorded run. Check the runtime.")
    picked = info["selected"]
    description = (
        f"Bundle {state['version']} · {state['name']} · Seed {picked['seed']} · "
        f"Epoch {picked['epoch']} · {len(items):,} gallery photos"
    )
    print(json.dumps(dict(counts)))
    return render(data, items, counts, cases, description, limit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--count", type=int, default=4, help="Examples per transition type")
    args = parser.parse_args()
    page = build(args.data, args.run, args.count)
    output = args.run / "comparison.html"
    output.write_text(page, encoding="utf-8")
    print(output)
