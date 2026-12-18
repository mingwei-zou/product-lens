"""Reproducible product retrieval experiments with a validation-only selection rule."""

import hashlib
import json
import platform
from dataclasses import asdict
from pathlib import Path

import faiss
import numpy as np
import torch
import torchvision

from .data import load_data
from .model import Images, backbone, encode, head_for, project, train_head
from .retrieval import benchmark, category_report, metrics


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def log_mlflow(report, uri):
    import mlflow

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("product-lens")
    for result in report["models"]:
        with mlflow.start_run(run_name=result["name"]):
            mlflow.log_params(
                {
                    **report["config"],
                    "data_sha256": report["data_sha256"],
                    "seed": result["seed"],
                    "best_epoch": result["epoch"],
                }
            )
            for phase in ("val", "test"):
                mlflow.log_metrics(
                    {phase + "_" + k.replace("@", "_"): v for k, v in result[phase].items()}
                )


def run(
    data: Path,
    out: Path,
    size=128,
    epochs=8,
    seeds=(37, 71, 101),
    threads=2,
    tune_layer4=False,
    pretrained=True,
    profile=False,
    mlflow_uri=None,
):
    if epochs < 1 or not seeds or len(set(seeds)) != len(seeds) or size < 32:
        raise ValueError("Use positive epochs, unique seeds and image size >= 32")
    torch.set_num_threads(threads)
    torch.manual_seed(17)
    out.mkdir(parents=True, exist_ok=True)
    pools, audit = load_data(data)
    labels = {s: [x.class_id for x in g] for s, g in pools.items()}
    config = {
        "size": size,
        "epochs": epochs,
        "seeds": list(seeds),
        "threads": threads,
        "tune_layer4": tune_layer4,
        "pretrained": pretrained,
    }
    env = {
        "device": "cpu",
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "faiss": faiss.__version__,
    }
    print(audit["splits"], flush=True)
    write_json(out / "splits.json", {s: [asdict(i) for i in g] for s, g in pools.items()})
    images = {s: Images(data, g, size) for s, g in pools.items()}
    net = backbone(pretrained)
    if profile:
        with (
            torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True
            ) as trace,
            torch.inference_mode(),
        ):
            net(images["train"][0][None, ...])
        (out / "profile.txt").write_text(
            trace.key_averages().table(sort_by="self_cpu_time_total", row_limit=20)
        )
    features = {s: encode(net, images[s]) for s in ("train", "val")}
    baseline, _ = metrics(project(features["val"]).numpy(), labels["val"])
    candidates = [{"name": "frozen", "head": None, "seed": 17, "epoch": 0, "val": baseline}]
    history = {}
    for seed in seeds:
        for name in ["random", "hard"] + (["layer4"] if tune_layer4 else []):
            tune = None
            if name == "layer4":
                from copy import deepcopy

                tune = (deepcopy(net), images["train"], images["val"])
            best, log = train_head(features, pools, seed, epochs, name != "random", tune)
            history[f"{name}-{seed}"] = log
            candidates.append(dict(name=name, seed=seed, **best))
            print(
                f"{name}-{seed} best epoch {best['epoch']} validation mAP "
                f"{best['val']['mAP']:.4f}",
                flush=True,
            )
    write_json(out / "history.json", history)

    # Choose a family by its seed-mean validation mAP, then its best validation seed.
    families = list(dict.fromkeys(c["name"] for c in candidates))
    val = {
        n: float(np.mean([c["val"]["mAP"] for c in candidates if c["name"] == n]))
        for n in families
    }
    family = max(val, key=val.get)
    winner = max((c for c in candidates if c["name"] == family), key=lambda c: c["val"]["mAP"])
    test = encode(net, images["test"])
    results, examples = [], {}
    for c in candidates:
        inputs = test
        if "layer4" in c:
            net.layer4.load_state_dict(c["layer4"])
            inputs = encode(net, images["test"])
        with torch.no_grad():
            vec = project(inputs, head_for(c["head"])).contiguous()
        score, ranks = metrics(vec.numpy(), labels["test"])
        if c["name"] == "frozen":
            base_ranks = ranks
        if c is winner:
            selected = vec
            selected_metrics = score
            grouped = category_report(pools["test"], ranks)
        results.append({k: c[k] for k in ("name", "seed", "epoch", "val")} | {"test": score})
        changes = {"better": [], "worse": []}
        for (q, old, before), (_, new, after) in zip(base_ranks, ranks):
            if before == after:
                continue
            bucket = changes["better" if after < before else "worse"]
            if len(bucket) < 4:
                ids = [pools["test"][j].image_id for j in (q, old, new)]
                bucket.append(
                    {
                        "query": ids[0],
                        "baseline_match": ids[1],
                        "new_match": ids[2],
                        "baseline_rank": before,
                        "new_rank": after,
                    }
                )
        examples[f"{c['name']}-{c['seed']}"] = changes

    if tune_layer4:
        torch.manual_seed(17)
        net = backbone(pretrained)
        if "layer4" in winner:
            net.layer4.load_state_dict(winner["layer4"])
    picked = {k: winner[k] for k in ("name", "seed", "epoch")}
    means = {
        n: {
            k: float(np.mean([r["test"][k] for r in results if r["name"] == n]))
            for k in ("recall@1", "recall@10", "mAP")
        }
        for n in families
    }
    report = {
        **audit,
        "config": config,
        "environment": env,
        "models": results,
        "validation_mAP_mean": val,
        "selected": picked,
        "test_mean": means,
        "selected_by_category": grouped,
        "index": benchmark(selected.numpy(), labels["test"]),
    }
    h = hashlib.sha256(json.dumps([config, picked, audit], sort_keys=True).encode())
    h.update(selected.numpy().tobytes())
    report["version"] = h.hexdigest()[:16]
    state = {
        "version": report["version"],
        "name": f"resnet18-{family}",
        "size": size,
        "test": selected_metrics,
        "net": net.state_dict(),
        "head": winner["head"],
        "items": [asdict(x) for x in pools["test"]],
        "vectors": selected,
    }
    torch.save(state, out / "gallery.tmp")
    (out / "gallery.tmp").replace(out / "gallery.pt")
    write_json(out / "examples.json", examples)
    write_json(out / "metrics.json", report)
    print(json.dumps({"mean_test": means, "selected": picked, "index": report["index"]}, indent=2))
    if mlflow_uri:
        log_mlflow(report, mlflow_uri)
    return report
