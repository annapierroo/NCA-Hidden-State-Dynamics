"""Export what the in-browser NCA player needs from the thesis repository.

* weights of the trained checkpoints (read without PyTorch) -> docs/models/*.json (base64 float32)
* target silhouettes (72 x 72)                               -> docs/data/sim.json
* anatomical erasure masks (Experiment 2) and graft plans (Experiment 3), computed with
  latent_nca.anatomy and latent_nca.grafting, which do not require PyTorch

Usage:  python3 scripts/build_sim_data.py --repo . --out docs
"""

from __future__ import annotations

import argparse
import base64
import json
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

GRID = 72
# NCA grid of the experiments: 40 px targets with 16 px of padding, alive above alpha 0.1.
TARGET_SIZE = 40
PADDING = 16
ALPHA_THRESHOLD = 0.1
MODELS = [("growing", m) for m in ("gecko", "butterfly", "planaria", "spider")] + [
    ("persistent", m) for m in ("gecko", "butterfly", "planaria")
]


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
            json.dumps(
                {
                    "format": "float32-le",
                    "count": int(blob.size),
                    "b64": base64.b64encode(blob.tobytes()).decode(),
                }
            )
        )
        manifest[f"{system}/{morphology}"] = f"models/{name}"
    return manifest


# ---------------------------------------------------------------- targets
def load_target(repo: Path, morphology: str, size=TARGET_SIZE, padding=PADDING) -> np.ndarray:
    image = Image.open(repo / "data" / f"{morphology}.png").convert("RGBA")
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    values = np.asarray(image).astype(np.float32) / 255.0
    values[..., :3] *= values[..., 3:4]
    height, width = values.shape[:2]
    target = np.zeros((height + 2 * padding, width + 2 * padding, 4), dtype=np.float32)
    target[padding : padding + height, padding : padding + width] = values
    return target.transpose(2, 0, 1)  # [4, H, W]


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

    sys.path.insert(0, str(repo.resolve() / "src"))
    from latent_nca.anatomy import erasure_plan
    from latent_nca.grafting import graft_geometry

    grid = {"alpha_threshold": ALPHA_THRESHOLD, "target_size": TARGET_SIZE, "padding": PADDING}
    models = export_weights(repo, out)

    sim = {"grid": GRID, "models": models, "targets": {}, "exp2": {}, "exp3": {}}
    for morphology in ("gecko", "butterfly", "planaria", "spider"):
        target = load_target(repo, morphology)
        sim["targets"][morphology] = {"alpha": bits(target[3] > ALPHA_THRESHOLD)}
        if morphology in ("gecko", "butterfly"):
            plan = erasure_plan(target, morphology, **grid)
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
            regions, plans = graft_geometry(morphology, target, manipulation, **grid)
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
