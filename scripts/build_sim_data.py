#!/usr/bin/env python3
"""Export what the in-browser NCA player needs from the thesis repository.

* weights of the trained checkpoints (read without PyTorch) -> docs/models/*.json (base64 float32)
* target silhouettes (72 x 72)                               -> docs/data/sim.json
* anatomical erasure masks (Experiment 2) and graft plans (Experiment 3), computed with
  the repository's own geometry code, extracted from scripts/experiment_{2,3}.py

Usage:  python3 scripts/build_sim_data.py --repo . --out docs
"""
from __future__ import annotations

import argparse
import ast
import base64
import heapq
import json
import pickle
import zipfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, label
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

GRID = 72
MODELS = [
    ("growing", m) for m in ("gecko", "butterfly", "planaria", "spider")
] + [("persistent", m) for m in ("gecko", "butterfly", "planaria")]


# ---------------------------------------------------------------- checkpoints
class _Storage:
    def __init__(self, dtype):
        self.dtype = dtype


def _read_state_dict(path: Path) -> dict[str, np.ndarray]:
    archive = zipfile.ZipFile(path)
    prefix = archive.namelist()[0].split("/")[0]
    dtypes = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16}

    def rebuild(storage, offset, size, stride, *_):
        count = int(np.prod(size)) if len(size) else 1
        flat = storage[offset : offset + count]
        return np.lib.stride_tricks.as_strided(
            flat, shape=size, strides=[s * flat.itemsize for s in stride]
        ).copy()

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if name == "_rebuild_tensor_v2":
                return rebuild
            if name in dtypes:
                return _Storage(dtypes[name])
            if name == "OrderedDict":
                import collections

                return collections.OrderedDict
            return super().find_class(module, name)

        def persistent_load(self, pid):
            _, storage_type, key, _, _ = pid
            raw = archive.read(f"{prefix}/data/{key}")
            return np.frombuffer(raw, dtype=storage_type.dtype)

    state = Unpickler(archive.open(f"{prefix}/data.pkl")).load()
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    return {k: np.asarray(v) for k, v in state.items()}


def export_weights(repo: Path, out: Path) -> dict:
    (out / "models").mkdir(parents=True, exist_ok=True)
    manifest = {}
    for system, morphology in MODELS:
        checkpoint = repo / "checkpoints" / system / morphology / "model.pt"
        if not checkpoint.exists():
            continue
        state = _read_state_dict(checkpoint)
        w1 = state["perception.weight"].reshape(128, 48)
        b1 = state["perception.bias"].reshape(128)
        w2 = state["update.weight"].reshape(16, 128)
        b2 = state["update.bias"].reshape(16)
        blob = np.concatenate([w1.ravel(), b1, w2.ravel(), b2]).astype("<f4")
        name = f"{system}_{morphology}.json"  # base64 float32: a text format any static host serves
        (out / "models" / name).write_text(
            json.dumps({"format": "float32-le", "count": int(blob.size), "b64": base64.b64encode(blob.tobytes()).decode()})
        )
        manifest[f"{system}/{morphology}"] = f"models/{name}"
    return manifest


# ---------------------------------------------------------------- targets
def load_target(repo: Path, morphology: str, size=40, padding=16) -> np.ndarray:
    image = Image.open(repo / "data" / f"{morphology}.png").convert("RGBA")
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    values = np.asarray(image).astype(np.float32) / 255.0
    values[..., :3] *= values[..., 3:4]
    height, width = values.shape[:2]
    target = np.zeros((height + 2 * padding, width + 2 * padding, 4), dtype=np.float32)
    target[padding : padding + height, padding : padding + width] = values
    return target.transpose(2, 0, 1)  # [4, H, W]


# ---------------------------------------------------------------- repo geometry code
def _extract(path: Path, names: set[str], namespace: dict) -> None:
    tree = ast.parse(path.read_text())
    keep = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            keep.append(node)
        elif isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if set(targets) & names:
                keep.append(node)
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), namespace)


def load_geometry(repo: Path):
    base = {
        "np": np, "heapq": heapq, "Image": Image, "ImageDraw": ImageDraw,
        "label": label, "binary_dilation": binary_dilation, "csr_matrix": csr_matrix,
        "dijkstra": dijkstra, "dataclass": dataclass, "__builtins__": __builtins__,
        "annotations": None,
    }
    e2 = dict(base)
    _extract(
        repo / "scripts" / "experiment_2.py",
        {"PRIMITIVE_REGIONS", "PRIMITIVE_SOURCE_SIZE", "Settings", "localized_patch",
         "primitive_erasure_plan"},
        e2,
    )
    e3 = dict(base)
    e3["e2"] = SimpleNamespace(
        PRIMITIVE_REGIONS=e2["PRIMITIVE_REGIONS"], PRIMITIVE_SOURCE_SIZE=e2["PRIMITIVE_SOURCE_SIZE"]
    )
    _extract(
        repo / "scripts" / "experiment_3.py",
        {"CROSS", "INSERTION_CONTACT_PIXELS", "TRANSPLANTS", "primitive_masks",
         "attachment_anchor", "translated_candidates", "graft_plan", "transplant_plans",
         "tail_endpoint", "insertion_plan", "geometry"},
        e3,
    )
    return e2, e3


def yx(mask_or_points) -> list[list[int]]:
    arr = np.asarray(mask_or_points)
    if arr.dtype == bool:
        arr = np.argwhere(arr)
    return arr.astype(int).tolist()


def bits(mask: np.ndarray) -> list[str]:
    return ["".join("1" if v else "0" for v in row) for row in mask]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=".")
    parser.add_argument("--out", default="docs")
    args = parser.parse_args()
    repo, out = Path(args.repo), Path(args.out)
    (out / "data").mkdir(parents=True, exist_ok=True)

    models = export_weights(repo, out)
    e2, e3 = load_geometry(repo)
    cfg = e2["Settings"]()

    sim = {"grid": GRID, "models": models, "targets": {}, "exp2": {}, "exp3": {}}
    for morphology in ("gecko", "butterfly", "planaria", "spider"):
        target = load_target(repo, morphology)
        sim["targets"][morphology] = {"alpha": bits(target[3] > cfg.alpha_threshold)}
        if morphology in ("gecko", "butterfly"):
            plan = e2["primitive_erasure_plan"](target, morphology, cfg)
            sim["exp2"][morphology] = {
                name.removeprefix("erase_"): {
                    "pixels": yx(details["mask"]),
                    "target_fraction": round(details["actual_target_fraction"], 4),
                }
                for name, details in plan.items()
            }
    for manipulation in ("transplant", "insertion"):
        sim["exp3"][manipulation] = {}
        for morphology in ("gecko", "planaria"):
            target = load_target(repo, morphology)
            regions, plans = e3["geometry"](morphology, target, cfg, manipulation)
            sim["exp3"][manipulation][morphology] = {
                "regions": {k: yx(v) for k, v in regions.items()},
                "plans": {
                    wound: {
                        "donor": plan["donor"],
                        "wound": yx(plan["wound"]) if plan["wound"].any() else [],
                        "source": yx(plan["source_yx"]),
                        "destination": yx(plan["destination_yx"]),
                    }
                    for wound, plan in plans.items()
                },
            }
    (out / "data" / "sim.json").write_text(json.dumps(sim, separators=(",", ":")))
    print("models:", sorted(models))
    print("sim.json:", (out / "data" / "sim.json").stat().st_size, "bytes")


if __name__ == "__main__":
    main()
