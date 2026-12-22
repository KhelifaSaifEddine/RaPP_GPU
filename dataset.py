"""Load the fixed A100 split. The packed graph tensors have no target field."""
import csv
import hashlib
import math
from collections import Counter
from pathlib import Path

import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

ROOT = Path(__file__).resolve().parent
def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)



def balanced():
    path = ROOT / "data/graphs.pt"
    if sha(path) != "c93f2a0d356e6b214bcbb04618986b7e321cb0384dd6339ed7b47fc0f70cdbc4":
        raise ValueError("Graph pack changed. Use the original balanced pack.")
    pack = load(path)
    rows = read(ROOT / "data/ground_truth.csv")
    if len(rows) != 1270 or len({r["sample"] for r in rows}) != 1270:
        raise ValueError("Expected 1,270 unique balanced samples")
    if Counter(r["model"] for r in rows) != Counter(dict.fromkeys(
            ["VGG16","VGG19","PoolFormer","MNASNet","ResNet50-v1"], 254)):
        raise ValueError("Expected 254 measurements per model")
    items = []
    for r in rows:
        i = int(r["static_row"])
        static = pack["static"][i:i+1]
        if static.shape != (1,5) or int(static[0,0]) != int(r["batch_size"]):
            raise ValueError(f"Batch mismatch for {r['sample']}")
        if not 0 < float(r["ground_truth_ms"]) < math.inf:
            raise ValueError(f"Invalid measurement for {r['sample']}")
        items.append((r, dict(**pack["graphs"][r["graph_key"]], static=static)))
    return items


def loader(records, stats, batch, seed):
    items = []
    nodes = {}
    for row, raw in records:
        # Share only the feature matrix. PyG constructs a new disjoint graph
        # batch on every iteration, so dropout is independent for each example.
        key = id(raw["x"])
        if key not in nodes:
            mu, sd = stats["x"]
            nodes[key] = (raw["x"] - mu) / sd
        mu, sd = stats["static"]
        d = Data(x=nodes[key], edge_index=raw["edge_index"],
                 static=(raw["static"] - mu) / sd)
        items.append(d)
    return DataLoader(items, batch_size=batch, shuffle=False, num_workers=0,
                      generator=torch.Generator().manual_seed(seed))



def repvgg():
    graphs = load(ROOT / "data/repvgg_b3g4.pt")
    rows = read(ROOT / "data/repvgg_ground_truth.csv")
    if len(rows)!=4 or {int(r["batch_size"]) for r in rows}!={8,32,64,128}:
        raise ValueError("Expected four RepVGG workloads")
    items = []
    for r in rows:
        g = graphs[r["graph_key"]]
        if int(g["static"][0,0]) != int(r["batch_size"]) or not 0<float(r["ground_truth_ms"])<math.inf:
            raise ValueError("Invalid RepVGG workload")
        items.append((r,g))
    return items
