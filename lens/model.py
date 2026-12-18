"""Shared image encoder, minibatch mining and optional layer 4 tuning."""

from collections import defaultdict
from math import ceil

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from .data import read_image
from .retrieval import metrics


def preprocess(size):
    return transforms.Compose(
        [
            transforms.Resize((size, size), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def backbone(pretrained=True):
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.resnet18(weights=weights)
    net.fc = nn.Identity()
    return net.eval().requires_grad_(False)


class Images(Dataset):
    def __init__(self, root, items, size):
        self.root, self.items, self.transform = root, items, preprocess(size)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.transform(read_image(self.root, self.items[index]))


@torch.no_grad()
def encode(net, dataset, batch=32):
    net.eval()
    return torch.cat([net(x) for x in DataLoader(dataset, batch_size=batch)])


def project(features, head=None):
    # Input scaling is shared with inference and keeps gradient magnitudes stable.
    unit = F.normalize(features, dim=1)
    return unit if head is None else F.normalize(head(unit), dim=1)


def paired_batches(items, seed, batch_products=16):
    """Draw two distinct views per identity, without sampling singleton classes."""
    groups = defaultdict(list)
    for i, item in enumerate(items):
        groups[item.class_id].append(i)
    groups = [v for v in groups.values() if len(v) >= 2]
    if len(groups) < 2:
        raise ValueError("Need at least two training products with two views each")
    gen = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(groups), generator=gen)
    for ids in order.chunk(ceil(len(groups) / batch_products)):
        if len(ids) < 2:
            continue
        choices = []
        for pid in ids:
            pool = groups[pid]
            views = torch.randperm(len(pool), generator=gen)[:2]
            choices.extend(pool[k] for k in views)
        yield torch.tensor(choices)


def negatives(z, categories, hard, rng):
    """Positions 2i and 2i+1 are always distinct views of the same identity."""
    group = torch.arange(len(z)) // 2
    valid = group[:, None] != group[None, :]
    if hard:
        same = (categories[:, None] == categories[None, :]) & valid
        valid = torch.where(same.any(1, keepdim=True), same, valid)
        scores = z.detach() @ z.detach().T
    else:
        scores = torch.rand(valid.shape, generator=rng)
    return scores.masked_fill(~valid, float("-inf")).argmax(dim=1)


def train_head(features, pools, seed, epochs, hard, tune=None):
    """Tune val mAP only. Pass (network, train_images, val_images) to unfreeze layer 4."""
    torch.manual_seed(seed)
    head = nn.Linear(512, 128, bias=False)
    params = [{"params": head.parameters(), "lr": 0.002}]
    if tune:
        net, train_images, val_images = tune
        net.layer4.requires_grad_(True)
        # Leave BatchNorm running statistics frozen on small identity-balanced batches.
        params.append({"params": net.layer4.parameters(), "lr": 1e-5})
    optimizer = torch.optim.AdamW(params, weight_decay=0.001)
    rng = torch.Generator().manual_seed(seed)
    val_labels = [x.class_id for x in pools["val"]]
    categories = torch.tensor([x.super_class_id for x in pools["train"]])
    history, best = [], None
    for epoch in range(1, epochs + 1):
        losses = []
        for ids in paired_batches(pools["train"], seed * 1000 + epoch):
            batch = (
                net(torch.stack([train_images[i] for i in ids]))
                if tune
                else features["train"][ids]
            )
            z = project(batch, head)
            positives = torch.arange(len(z)) ^ 1
            neg = negatives(z, categories[ids], hard, rng)
            loss = F.triplet_margin_loss(z, z[positives], z[neg], margin=0.2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        with torch.no_grad():
            valid = encode(net, val_images) if tune else features["val"]
            z = project(valid, head).numpy()
            score, _ = metrics(z, val_labels)
        history.append({"epoch": epoch, "loss": sum(losses) / len(losses), **score})
        if best is None or score["mAP"] > best["val"]["mAP"]:
            best = {"val": score, "epoch": epoch, "head": head.weight.detach().clone()}
            if tune:
                best["layer4"] = {k: v.clone() for k, v in net.layer4.state_dict().items()}
    return best, history


def head_for(state):
    if state is None:
        return None
    layer = nn.Linear(512, 128, bias=False)
    layer.load_state_dict({"weight": state})
    return layer.eval()
