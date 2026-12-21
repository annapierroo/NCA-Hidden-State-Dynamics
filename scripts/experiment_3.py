"""Experiment 3: hidden-state transplant and insertion with paired restoration conditions."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from latent_nca.artifacts import file_sha256, save_json, save_npz, write_csv
from latent_nca.data.device import get_device, seed_everything
from latent_nca.data.images import load_distill_target
from latent_nca.evaluation import (
    REGIME_METRIC_NAMES,
    first_sustained_step,
    in_target_regime,
    regime_metrics,
)
from latent_nca.grafting import MANIPULATIONS, graft_geometry
from latent_nca.models import load_growing_checkpoint
from latent_nca.paired_systems import (
    SYSTEMS,
    PairedRunSettings,
    calibrate_target_regime,
    checkpoint_path,
    develop_to_target,
    train_missing_checkpoints,
)
from latent_nca.plotting import (
    plot_final_population,
    pyplot,
    rgba_on_white,
    save_figure,
    set_mse_log_scale,
)

PROTOCOL = "experiment_3_translation_only_v1"
MORPHOLOGIES = ("gecko", "planaria")
# Per-step metrics stored in each replicate archive.
TRAJECTORY_METRICS = (*REGIME_METRIC_NAMES, "target_retention", "ectopic_growth")
# Settings recorded in the manifest; a change makes saved replicas incompatible.
MODEL_FIELDS = (
    "channels",
    "hidden_size",
    "target_size",
    "padding",
    "fire_rate",
    "beta",
    "alpha_threshold",
    "mature_start",
    "mature_stop",
    "development_limit",
    "attainment_patience",
    "recovery_patience",
    "calibration_replicates",
    "acceptance_quantile",
    "seed",
)
CONTINUATION_SEED_OFFSET = 1_000_000


def plan_grafts(morphology: str, target: np.ndarray, cfg: PairedRunSettings, manipulation: str):
    """Anatomical regions and graft plans on the NCA grid of ``cfg``."""
    return graft_geometry(
        morphology,
        target,
        manipulation,
        alpha_threshold=cfg.alpha_threshold,
        target_size=cfg.target_size,
        padding=cfg.padding,
    )


@dataclass(frozen=True)
class Condition:
    name: str
    label: str
    wound: str | None = None
    donor: str | None = None
    reference: str = "original"


def build_conditions(plans, system="persistent", persistent_local_beta=0.1):
    """Control plus one condition per graft; Persistent adds a local-restore variant if enabled.

    ``reference`` selects the hidden-state reference after the freeze: the original mature
    state, the donor values inside the graft (Growing), or local donor restoration (Persistent).
    """
    result = [Condition("control", "Control")]
    for wound, plan in plans.items():
        donor = plan["donor"]
        if wound.startswith("insertion_"):
            name, title = f"insert_{donor}", f"Insert second {donor}"
        else:
            name, title = f"transplant_{wound}_from_{donor}", f"{wound.capitalize()} <- {donor}"
        result.append(
            Condition(
                name,
                title
                + (" | donor reference" if system == "growing_restore" else " | free after freeze"),
                wound,
                donor,
                "donor" if system == "growing_restore" else "original",
            )
        )
        if system == "persistent" and persistent_local_beta > 0:
            result.append(
                Condition(
                    name + "_local_restore",
                    title + f" | local restore beta={persistent_local_beta:g}",
                    wound,
                    donor,
                    "donor_local",
                )
            )
    return tuple(result)


def grafted_state(mature, condition, plans):
    """Erase the wound in all channels, then copy only the donor's hidden channels."""
    state = mature.clone()
    if condition.wound is None:
        return state, None
    plan = plans[condition.wound]
    state[:, :, torch.as_tensor(plan["wound"], device=state.device)] = 0
    source = torch.as_tensor(plan["source_yx"], device=state.device)
    destination = torch.as_tensor(plan["destination_yx"], device=state.device)
    values = mature[0, 4:, source[:, 0], source[:, 1]].clone()
    state[0, 4:, destination[:, 0], destination[:, 1]] = values
    return state, (destination, values)


def grafted_state_and_reference(mature, condition, plans):
    """Grafted state, frozen graft values, and the mature reference carrying the donor values."""
    state, frozen = grafted_state(mature, condition, plans)
    reference = mature.clone()
    if frozen is not None:
        destination, values = frozen
        reference[0, 4:, destination[:, 0], destination[:, 1]] = values
    return state, frozen, reference


def composite_target(target, condition, plans):
    """Analytical composite for evaluation only; never pasted into the NCA."""
    result = target.copy()
    if condition.donor is not None:
        plan = plans[condition.wound]
        source, destination = plan["source_yx"], plan["destination_yx"]
        result[:, plan["wound"]] = 0
        result[:, destination[:, 0], destination[:, 1]] = target[:, source[:, 0], source[:, 1]]
    return result


def restore_graft_hidden(state, frozen, beta):
    """Restore only graft hidden vectors; leave RGBA and all other cells unchanged."""
    destination, values = frozen
    y, x = destination[:, 0], destination[:, 1]
    state[0, 4:, y, x] = torch.lerp(state[0, 4:, y, x], values, beta)
    return state


def advance(
    model, state, reference, system, cfg, frozen, step, freeze_steps, persistent_local_beta=0.0
):
    """Advance one step and intervene; None marks a non-finite state.

    The graft freeze comes last so that it overrides restoration while it is active.
    """
    result = model(state, update_probability=cfg.fire_rate)
    if not bool(torch.isfinite(result).all()):
        return None
    if system == "growing_restore":
        result[:, 4:] = torch.lerp(result[:, 4:], reference[:, 4:], cfg.beta)
    elif frozen is not None and step > freeze_steps and persistent_local_beta > 0:
        result = restore_graft_hidden(result, frozen, persistent_local_beta)
    if frozen is not None and step <= freeze_steps:
        destination, values = frozen
        result[0, 4:, destination[:, 0], destination[:, 1]] = values
    return result if bool(torch.isfinite(result).all()) else None


def measure_state(state, target, threshold):
    """Morphology metrics plus target retention and ectopic growth, over target area."""
    visible = state[0, :4].detach().cpu().numpy().astype(np.float64)
    active, foreground = visible[3] > threshold, target[3] > threshold
    area = int(foreground.sum())
    return np.r_[
        regime_metrics(visible, target, threshold),
        (active & foreground).sum() / area,
        (active & ~foreground).sum() / area,
    ]


@torch.no_grad()
def simulate(
    model,
    target,
    mature,
    system,
    plans,
    cfg,
    regime,
    replicate,
    horizon,
    freeze_steps,
    persistent_local_beta=0.1,
):
    specs = build_conditions(plans, system, persistent_local_beta)
    snapshot_steps = np.array(
        sorted(
            {0, horizon, freeze_steps, min(freeze_steps + 1, horizon)}
            | {t for t in (1, 10, 100, 500) if t <= horizon}
            | set(range(1000, horizon + 1, 1000))
        )
    )
    snapshots = np.full(
        (len(specs), len(snapshot_steps), 4, *mature.shape[-2:]), np.nan, np.float32
    )
    metrics = np.full((len(specs), horizon + 1, len(TRAJECTORY_METRICS)), np.nan)
    modified_metrics = np.full_like(metrics, np.nan)
    modified_targets = []
    in_target = np.zeros((len(specs), horizon + 1), dtype=bool)
    failures = np.full(len(specs), -1, dtype=int)
    snapshot_indices = {int(step): index for index, step in enumerate(snapshot_steps)}
    target_array = target[0].detach().cpu().numpy().astype(np.float64)
    for index, condition in enumerate(specs):
        seed_everything(cfg.seed + CONTINUATION_SEED_OFFSET + replicate, mature.device)
        state, frozen, donor_reference = grafted_state_and_reference(mature, condition, plans)
        desired = composite_target(target_array, condition, plans)
        modified_targets.append(desired)
        for step in range(horizon + 1):
            if step:
                state = advance(
                    model,
                    state,
                    donor_reference
                    if condition.reference == "donor" and step > freeze_steps
                    else mature,
                    system,
                    cfg,
                    frozen,
                    step,
                    freeze_steps,
                    persistent_local_beta if condition.reference == "donor_local" else 0.0,
                )
            if state is None or not bool(torch.isfinite(state).all()):
                failures[index] = step
                break
            values = measure_state(state, target_array, cfg.alpha_threshold)
            composite_values = measure_state(state, desired, cfg.alpha_threshold)
            if not np.isfinite(values).all() or not np.isfinite(composite_values).all():
                failures[index] = step
                break
            metrics[index, step] = values
            modified_metrics[index, step] = composite_values
            in_target[index, step] = in_target_regime(values, regime)
            if step in snapshot_indices:
                snapshots[index, snapshot_indices[step]] = state[0, :4].detach().cpu().numpy()
    return {
        "steps": np.arange(horizon + 1),
        "condition_names": np.array([c.name for c in specs]),
        "condition_references": np.array([c.reference for c in specs]),
        "metric_names": np.array(TRAJECTORY_METRICS),
        "metrics": metrics,
        "modified_target_metrics": modified_metrics,
        "modified_targets": np.asarray(modified_targets, dtype=np.float32),
        "in_target": in_target,
        "numerical_failure_step": failures,
        "snapshot_steps": snapshot_steps,
        "snapshots": snapshots,
        "mature_state": mature[0].detach().cpu().numpy(),
    }


def plot_graft_preview(path, target, regions, plans):
    plt = pyplot()
    fig, axes = plt.subplots(1, len(plans) + 1, figsize=(4 * (len(plans) + 1), 4))
    for axis in axes:
        axis.imshow(rgba_on_white(target))
        axis.set(xticks=[], yticks=[])
    colors = ("#d04d45", "#3d9d78", "#357abb", "#777777")
    for (name, mask), color in zip(regions.items(), colors):
        points = np.argwhere(mask)
        axes[0].scatter(
            points[:, 1], points[:, 0], color=color, marker="s", s=13, alpha=0.45, label=name
        )
    axes[0].set_title("Anatomical regions")
    axes[0].legend(fontsize=9)
    for axis, (wound, plan) in zip(axes[1:], plans.items()):
        removed = np.argwhere(plan["wound"])
        pasted = plan["destination_yx"]
        if len(removed):
            axis.scatter(
                removed[:, 1],
                removed[:, 0],
                color="#d04d45",
                marker="s",
                s=18,
                alpha=0.6,
                label="Wound",
            )
        axis.scatter(
            pasted[:, 1],
            pasted[:, 0],
            facecolors="none",
            edgecolors="#357abb",
            marker="s",
            s=25,
            label="Inserted hidden footprint"
            if wound.startswith("insertion_")
            else "Frozen hidden transplant",
        )
        contact = plan["contact_yx"]
        axis.scatter(
            contact[:, 1],
            contact[:, 0],
            color="#d04d45",
            marker="s",
            s=25,
            label=f"Shared-edge contact ({len(contact)} graft cells)",
        )
        anchor_y, anchor_x = plan["wound_attachment_yx"]
        axis.scatter(anchor_x, anchor_y, color="#161616", marker="x", s=35, label="Attachment")
        axis.set_title(
            f"Insertion: second {plan['donor']}\nHidden channels only"
            if wound.startswith("insertion_")
            else f"Transplant: {wound} <- {plan['donor']}\nHidden channels only"
        )
    fig.legend(
        *axes[-1].get_legend_handles_labels(),
        fontsize=8,
        loc="lower center",
        ncol=3,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save_figure(fig, path)


def preview(args):
    folder = Path(args.output_root) / "previews"
    folder.mkdir(parents=True, exist_ok=True)
    cfg = PairedRunSettings()
    for morphology in args.morphologies:
        target = load_distill_target(
            Path(args.data_dir) / f"{morphology}.png", cfg.target_size, cfg.padding
        )
        array = target[0].numpy()
        regions, plans = plan_grafts(morphology, array, cfg, args.manipulation)
        path = folder / f"{morphology}.png"
        plot_graft_preview(path, array, regions, plans)
        print(f"Saved anatomical preview: {path.resolve()}", flush=True)
        for name, plan in plans.items():
            print(
                f"{morphology}/{name}: {len(plan['contact_yx'])} graft cells share an edge "
                f"with the original morphology; contact (y, x)={plan['contact_yx'].tolist()}",
                flush=True,
            )


def pillow_version() -> str:
    """Installed Pillow version; Pillow 13 resizes the targets differently (see pyproject.toml)."""
    import PIL

    if int(PIL.__version__.split(".")[0]) >= 13:
        raise RuntimeError(
            f"Pillow {PIL.__version__} changes the target masks; install Pillow < 13"
        )
    return PIL.__version__


def no_effect_rows(morphology: str, target: np.ndarray, cfg: PairedRunSettings) -> list[dict]:
    """Alpha-mask IoU between the original target and each analytical composite.

    This is the IoU with the composite of a state that keeps the original morphology, as if the
    manipulation had no effect. Removed cells are the wound; copied cells are the donor.
    """
    original = target[3] > cfg.alpha_threshold
    rows = []
    for manipulation in MANIPULATIONS:
        _, plans = plan_grafts(morphology, target, cfg, manipulation)
        for condition in build_conditions(plans, system="growing_restore")[1:]:
            plan = plans[condition.wound]
            composite = composite_target(target, condition, plans)[3] > cfg.alpha_threshold
            union = int((original | composite).sum())
            rows.append(
                {
                    "morphology": morphology,
                    "manipulation": manipulation,
                    "condition": condition.name,
                    "wound_region": "" if manipulation == "insertion" else condition.wound,
                    "donor_region": condition.donor,
                    "removed_cells": int(plan["wound"].sum()),
                    "copied_cells": int(plan["donor_pixels"]),
                    "target_cells": int(original.sum()),
                    "composite_cells": int(composite.sum()),
                    "no_effect_iou": float((original & composite).sum() / union) if union else 1.0,
                }
            )
    return rows


def no_effect(args):
    print(f"Pillow {pillow_version()}", flush=True)
    cfg = PairedRunSettings()
    rows = []
    for morphology in args.morphologies:
        target = load_distill_target(
            Path(args.data_dir) / f"{morphology}.png", cfg.target_size, cfg.padding
        )
        rows.extend(no_effect_rows(morphology, target[0].numpy(), cfg))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)
    for row in rows:
        print(
            f"{row['morphology']}/{row['condition']}: removed {row['removed_cells']}, "
            f"copied {row['copied_cells']}, no-effect IoU {row['no_effect_iou']:.3f}",
            flush=True,
        )
    print(f"Saved {output}", flush=True)


def summarize_replicate(payload, metadata, patience):
    rows = []
    for index, name in enumerate(payload["condition_names"]):
        failure = int(payload["numerical_failure_step"][index])
        flags = payload["in_target"][index]
        row = {
            "system": metadata["system"],
            "replicate": metadata["replicate"],
            "development_seed": metadata.get("development_seed"),
            "continuation_seed": metadata.get("continuation_seed"),
            "condition": str(name),
            "hidden_reference": str(payload["condition_references"][index])
            if metadata["system"] == "growing_restore"
            or str(payload["condition_references"][index]) == "donor_local"
            else "none",
            "numerical_failure_step": failure if failure >= 0 else None,
            "first_sustained_target_step": first_sustained_step(flags, patience),
            "fraction_final_200_in_target": float(flags[-min(200, len(flags)) :].mean()),
        }
        row.update(
            {
                f"final_{metric}": float(value) if np.isfinite(value) else None
                for metric, value in zip(
                    TRAJECTORY_METRICS, payload["metrics"][index, -1], strict=True
                )
            }
        )
        row.update(
            {
                f"final_composite_{metric}": float(value) if np.isfinite(value) else None
                for metric, value in zip(
                    TRAJECTORY_METRICS, payload["modified_target_metrics"][index, -1], strict=True
                )
            }
        )
        rows.append(row)
    return rows


def recorded_systems(manifest):
    entries = {
        system: {"conditions": manifest["conditions"][system], "signature": manifest["signature"]}
        for system in manifest["systems"]
    }
    entries.update(manifest.get("additional_systems", {}))
    return entries


def extend_manifest(manifest, expected, all_conditions, calibration_path):
    """Add a model without changing the original run signature or its archives."""
    if not expected.keys() <= manifest.keys():
        raise ValueError("Inputs/protocol changed; choose a new output root")
    signed = {key: manifest[key] for key in expected}
    digest = hashlib.sha256(json.dumps(signed, sort_keys=True).encode()).hexdigest()
    if digest != manifest["signature"]:
        raise ValueError("The original manifest signature is invalid; do not extend this run")
    for key, value in expected.items():
        if key not in {"systems", "conditions"} and manifest[key] != value:
            raise ValueError(f"Inputs/protocol changed ({key}); choose a new output root")
    entries = recorded_systems(manifest)
    for system in manifest["systems"]:
        if entries[system]["conditions"] != all_conditions[system]:
            raise ValueError(f"Conditions changed for {system}; choose a new output root")
    updated = dict(manifest)
    additions = dict(manifest.get("additional_systems", {}))
    for system in expected["systems"]:
        if system in manifest["systems"]:
            continue
        if not calibration_path.is_file():
            raise ValueError("Extending a run requires its original calibration.json")
        specification = {
            **expected,
            "systems": [system],
            "conditions": {system: all_conditions[system]},
            "calibration_sha256": file_sha256(calibration_path),
        }
        signature = hashlib.sha256(json.dumps(specification, sort_keys=True).encode()).hexdigest()
        if system in additions:
            if (
                additions[system]["signature"] != signature
                or additions[system]["conditions"] != all_conditions[system]
            ):
                raise ValueError(
                    f"Inputs/calibration changed for {system}; choose a new output root"
                )
        else:
            additions[system] = {
                "conditions": all_conditions[system],
                "signature": signature,
                "calibration_sha256": specification["calibration_sha256"],
                "implementation_sha256": file_sha256(Path(__file__)),
                "definition": "Same manipulation and freeze duration. "
                + (
                    "Persistent compares free release and local donor restoration after freeze."
                    if system == "persistent"
                    else "Growing restores toward donor hidden values in the graft and the original reference elsewhere."
                ),
            }
    if additions:
        updated["additional_systems"] = additions
    return updated


def plot_folder(folder, snapshot_replicates=3):
    plt = pyplot()

    manifest = json.loads((folder / "manifest.json").read_text())
    output = folder / "analysis"
    output.mkdir(exist_ok=True)
    entries = recorded_systems(manifest)
    systems = [system for system in SYSTEMS if system in entries]
    fig, axes = plt.subplots(4, len(systems), figsize=(6.5 * len(systems), 13), squeeze=False)
    palette = plt.get_cmap("tab10")
    summaries = []
    for column, system in enumerate(systems):
        specs = [Condition(**entry) for entry in entries[system]["conditions"]]
        wounds = list(dict.fromkeys(condition.wound for condition in specs))
        records = []
        for path in sorted((folder / system).glob("replicate_*.npz")):
            with np.load(path, allow_pickle=False) as archive:
                record = {key: archive[key] for key in archive.files}
            meta = json.loads(str(record["metadata"]))
            if meta["signature"] != entries[system]["signature"]:
                raise ValueError(f"Different experiment protocol: {path}")
            summaries.extend(
                summarize_replicate(record, meta, manifest["model"]["recovery_patience"])
            )
            records.append((record, meta))
        for row, (field, metric, target_name) in enumerate(
            (
                ("metrics", "target_mse", "original target"),
                ("metrics", "alpha_iou", "original target"),
                ("modified_target_metrics", "target_mse", "analytical composite"),
                ("modified_target_metrics", "alpha_iou", "analytical composite"),
            )
        ):
            axis = axes[row, column]
            for index, condition in enumerate(specs):
                if not records:
                    continue
                values = np.stack(
                    [
                        record[field][index, :, TRAJECTORY_METRICS.index(metric)]
                        for record, _ in records
                    ]
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    lower, median, upper = np.nanquantile(values, [0.25, 0.5, 0.75], axis=0)
                if metric == "target_mse":
                    lower, median, upper = [
                        np.ma.masked_less_equal(value, 0) for value in (lower, median, upper)
                    ]
                time = records[0][0]["steps"]
                color = palette(wounds.index(condition.wound))
                axis.plot(
                    time,
                    median,
                    color=color,
                    linestyle="--" if condition.reference in {"donor", "donor_local"} else "-",
                    label=condition.label,
                    linewidth=1.4,
                )
                axis.fill_between(
                    time,
                    lower,
                    upper,
                    where=np.isfinite(values).sum(axis=0) >= 2,
                    color=color,
                    alpha=0.15,
                )
            if metric == "target_mse":
                set_mse_log_scale(axis)
            else:
                axis.set_ylim(-0.02, 1.02)
            axis.axvline(manifest["freeze_steps"], color="#777777", linestyle="--", linewidth=1)
            axis.set(
                title=f"{system} (n={len(records)}): {metric} vs {target_name}",
                xlabel="Steps after Manipulation",
            )
            axis.grid(alpha=0.2)
        if not records:
            continue
        control_means = np.array([np.nanmean(record["metrics"][0, :, 0]) for record, _ in records])
        selected = np.argsort(abs(control_means - np.median(control_means)), kind="stable")[
            :snapshot_replicates
        ]
        for index in selected:
            record, meta = records[index]
            image, grid = plt.subplots(
                len(specs),
                len(record["snapshot_steps"]) + 2,
                figsize=(2 * (len(record["snapshot_steps"]) + 2), 1.8 * len(specs)),
                squeeze=False,
            )
            for row, condition in enumerate(specs):
                frames = [
                    record["mature_state"][:4],
                    record["modified_targets"][row],
                    *record["snapshots"][row],
                ]
                for col, frame in enumerate(frames):
                    axis = grid[row, col]
                    if np.isfinite(frame).all():
                        axis.imshow(rgba_on_white(frame))
                    else:
                        axis.text(
                            0.5, 0.5, "Numerically\ndiverged", ha="center", va="center", fontsize=8
                        )
                    axis.set(xticks=[], yticks=[])
                    if row == 0:
                        axis.set_title(
                            "Mature, pre-manipulation"
                            if col == 0
                            else "Analytical composite"
                            if col == 1
                            else f"t={record['snapshot_steps'][col - 2]}",
                            fontsize=9,
                        )
                    if col == 0:
                        axis.set_ylabel(
                            condition.label.replace(" | ", "\n"),
                            fontsize=8,
                            rotation=0,
                            ha="right",
                            va="center",
                            labelpad=8,
                        )
            image.suptitle(f"{folder.name}: {system} | paired replica {meta['replicate']:03d}")
            image.tight_layout(rect=(0, 0, 1, 0.97))
            destination = output / system
            destination.mkdir(exist_ok=True)
            save_figure(image, destination / f"snapshots_replica_{meta['replicate']:03d}.png")
    for column in range(len(systems)):
        axes[-1, column].legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=1, fontsize=8, frameon=False
        )
    title = (
        "hidden insertion comparison"
        if manifest.get("manipulation") == "insertion"
        else "transplant reference comparison"
    )
    fig.suptitle(f"{folder.name}: {title} | median and IQR")
    fig.tight_layout(rect=(0, 0.14, 1, 0.95))
    fig.savefig(output / "morphology_metrics.png", dpi=250)
    plt.close(fig)
    write_csv(output / "per_run_summary.csv", summaries)


def train(args) -> None:
    train_missing_checkpoints(
        args.morphologies,
        ("persistent",),
        checkpoint_root=Path(args.checkpoint_root),
        checkpoint_tag=args.checkpoint_tag,
        data_dir=Path(args.data_dir),
        device=args.device,
        training_seed=args.training_seed,
    )


def run(args):
    insertion = args.manipulation == "insertion"
    local_beta = args.persistent_local_beta
    if not np.isfinite(local_beta) or not 0 <= local_beta <= 1:
        raise ValueError("persistent-local-beta must be finite and between 0 and 1")
    systems = tuple(args.systems)
    if (
        min(args.replicates, args.calibration_replicates, args.freeze_steps) < 1
        or args.horizon <= args.freeze_steps
    ):
        raise ValueError(
            "Use positive replicate/freeze counts and a horizon longer than the freeze"
        )
    cfg = PairedRunSettings(
        seed=args.seed, calibration_replicates=args.calibration_replicates, beta=0.1
    )
    device = get_device(args.device)
    paths = {
        (morphology, system): checkpoint_path(
            Path(args.checkpoint_root), morphology, system, args.checkpoint_tag
        )
        for morphology in args.morphologies
        for system in SYSTEMS
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Train the Persistent planaria with: "
                "PYTHONPATH=src .venv/bin/python -m scripts.experiment_3 train --morphologies planaria"
            )
    for morphology in args.morphologies:
        target_path = Path(args.data_dir) / f"{morphology}.png"
        target = load_distill_target(target_path, cfg.target_size, cfg.padding, device)
        array = target[0].detach().cpu().numpy()
        regions, plans = plan_grafts(morphology, array, cfg, args.manipulation)
        all_conditions = {
            system: [vars(condition) for condition in build_conditions(plans, system, local_beta)]
            for system in SYSTEMS
        }
        mask_hash = hashlib.sha256(
            b"".join(
                plan[key].tobytes()
                for plan in plans.values()
                for key in ("wound", "source_yx", "destination_yx")
            )
        ).hexdigest()
        expected = {
            "protocol": PROTOCOL,
            "manipulation": args.manipulation,
            "model": {key: getattr(cfg, key) for key in MODEL_FIELDS},
            "freeze_steps": args.freeze_steps,
            "persistent_local_beta": local_beta,
            "horizon": args.horizon,
            "systems": list(systems),
            "conditions": {system: all_conditions[system] for system in systems},
            "geometry_sha256": mask_hash,
            "target_sha256": file_sha256(target_path),
            "checkpoints": {system: file_sha256(paths[morphology, system]) for system in SYSTEMS},
            "device": str(device),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "python": platform.python_version(),
        }
        signature = hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()
        folder = Path(args.output_root) / morphology
        folder.mkdir(parents=True, exist_ok=True)
        manifest_path = folder / "manifest.json"
        if manifest_path.exists():
            previous = json.loads(manifest_path.read_text())
            manifest = extend_manifest(
                previous, expected, all_conditions, folder / "calibration.json"
            )
            if manifest != previous:
                save_json(manifest_path, manifest)
        else:
            if any(folder.iterdir()):
                raise FileExistsError(f"Output is not empty and has no manifest: {folder}")
            save_json(
                manifest_path,
                {
                    **expected,
                    "signature": signature,
                    "implementation_sha256": file_sha256(Path(__file__)),
                    "geometry": {
                        wound: {
                            "donor": plan["donor"],
                            "translation_yx": plan["translation_yx"],
                            "donor_attachment_yx": plan["donor_attachment_yx"],
                            "wound_attachment_yx": plan["wound_attachment_yx"],
                            "wound_pixels": int(plan["wound"].sum()),
                            "donor_pixels": plan["donor_pixels"],
                            "graft_pixels": len(plan["destination_yx"]),
                            "contact_pixels": len(plan["contact_yx"]),
                            "contact_yx": plan["contact_yx"].tolist(),
                            "graft_background_pixels": int(
                                (plan["footprint"] & ~(array[3] > cfg.alpha_threshold)).sum()
                            ),
                        }
                        for wound, plan in plans.items()
                    },
                    "definition": (
                        "t=0 follows target attainment. Donor hidden vectors come from the same replica's "
                        "fixed mature state and are copied with integer translation only: no rotation, "
                        "resizing, cropping or retained-foreground overlap. Transplant erases the wound in "
                        "all channels; insertion erases nothing and adds a gecko tail below the terminal "
                        "tail contour or a planaria head after the tail tip. No donor RGBA is copied. "
                        "Only the complete donor silhouette is frozen for updates 1..freeze_steps. "
                        "Growing restores all hidden cells with beta=0.1 after each update. During freeze "
                        "the original mature reference is used and the graft freeze overrides restoration. "
                        "After release, donor values replace the reference only inside the graft footprint; "
                        "the original mature reference is retained everywhere else, including background. "
                        "Persistent compares free evolution with local donor restoration after freeze "
                        "when persistent_local_beta is positive; all other Persistent cells evolve freely. "
                        "RGBA composites are evaluation references only, never interventions; regime flags "
                        "refer to the original target. Planaria regions are longitudinal thirds."
                    ),
                },
            )
        plot_graft_preview(
            folder / ("insertion_preview.png" if insertion else "transplant_preview.png"),
            array,
            regions,
            plans,
        )
        models = {
            system: load_growing_checkpoint(
                paths[morphology, system],
                channels=cfg.channels,
                hidden_size=cfg.hidden_size,
                update_probability=cfg.fire_rate,
                device=device,
            )
            for system in SYSTEMS
        }
        calibration = folder / "calibration.json"
        if calibration.exists():
            regime = json.loads(calibration.read_text())
        else:
            regime, _ = calibrate_target_regime(models, target, cfg)
            save_json(calibration, regime)
        for system in systems:
            signature = recorded_systems(json.loads(manifest_path.read_text()))[system]["signature"]
            model = models[system]
            destination = folder / system
            destination.mkdir(exist_ok=True)
            for replicate in range(args.replicates):
                path = destination / f"replicate_{replicate:03d}.npz"
                excluded = path.with_suffix(".json")
                if path.exists() or excluded.exists():
                    if path.exists():
                        with np.load(path, allow_pickle=False) as archive:
                            meta = json.loads(str(archive["metadata"]))
                    else:
                        meta = json.loads(excluded.read_text())
                    if meta["signature"] != signature:
                        raise ValueError(f"Incompatible saved replica: {path}")
                    print(f"Already recorded: {morphology}/{system}/{replicate:03d}", flush=True)
                    continue
                print(
                    f"{args.manipulation}: {morphology}/{system}, replica {replicate:03d}",
                    flush=True,
                )
                mature, mature_step, reason = develop_to_target(
                    model, target, regime, cfg, cfg.seed + replicate
                )
                metadata = {
                    "signature": signature,
                    "system": system,
                    "replicate": replicate,
                    "development_seed": cfg.seed + replicate,
                    "continuation_seed": cfg.seed + CONTINUATION_SEED_OFFSET + replicate,
                    "mature_step": mature_step,
                    "reason": reason,
                }
                if mature is None:
                    save_json(excluded, metadata)
                    continue
                result = simulate(
                    model,
                    target,
                    mature,
                    system,
                    plans,
                    cfg,
                    regime,
                    replicate,
                    args.horizon,
                    args.freeze_steps,
                    local_beta,
                )
                save_npz(path, **result, metadata=np.array(json.dumps(metadata)))
        plot_folder(folder, args.snapshot_replicates)


def plot(args):
    for morphology in args.morphologies:
        plot_folder(Path(args.output_root) / morphology, args.snapshot_replicates)


def final_snapshots(args):
    for morphology in args.morphologies:
        folder = Path(args.output_root) / morphology
        manifest = json.loads((folder / "manifest.json").read_text())
        horizon = int(manifest["horizon"])
        for system, entry in recorded_systems(manifest).items():
            specs = [Condition(**condition) for condition in entry["conditions"]]
            records = []
            for path in sorted((folder / system).glob("replicate_*")):
                if path.suffix == ".json":
                    meta = json.loads(path.read_text())
                    frames, failures = None, None
                elif path.suffix == ".npz":
                    with np.load(path, allow_pickle=False) as archive:
                        meta = json.loads(str(archive["metadata"]))
                        if archive["condition_names"].tolist() != [c.name for c in specs]:
                            raise ValueError(f"Different saved conditions: {path}")
                        indices = np.flatnonzero(archive["snapshot_steps"] == horizon)
                        if len(indices) != 1:
                            raise ValueError(
                                f"No unique saved final snapshot at t={horizon}: {path}"
                            )
                        frames = archive["snapshots"][:, int(indices[0])].copy()
                        failures = archive["numerical_failure_step"]
                else:
                    continue
                if meta["signature"] != entry["signature"] or meta["system"] != system:
                    raise ValueError(f"Different experiment protocol: {path}")
                records.append((int(meta["replicate"]), frames, failures))
            if not records:
                raise ValueError(f"No saved replicas: {folder / system}")
            records.sort(key=lambda record: record[0])
            if len({record[0] for record in records}) != len(records):
                raise ValueError(f"Duplicate saved replicas: {folder / system}")
            destination = folder / "analysis" / system
            destination.mkdir(parents=True, exist_ok=True)
            for index, condition in enumerate(specs):
                panels = {}
                for replica, frames, failures in records:
                    if frames is None:
                        panels[replica] = "Target not\nattained"
                    elif failures[index] >= 0 or not np.isfinite(frames[index]).all():
                        panels[replica] = "Numerically\ndiverged"
                    else:
                        panels[replica] = frames[index]
                title = condition.label.replace(" | ", "\n")
                path = destination / f"final_t{horizon}__{condition.name}.png"
                plot_final_population(
                    path,
                    panels,
                    f"{morphology}: {system} | t={horizon} | n={len(records)}\n{title}",
                    columns=args.columns,
                )
                print(f"Saved final population: {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser(
        "train", help="Train missing Persistent checkpoints with the existing protocol"
    )
    training.add_argument("--training-seed", type=int, default=0)
    training.set_defaults(handler=train)
    running = commands.add_parser(
        "run",
        help="Run transplant or insertion with Growing restore and paired Persistent conditions",
    )
    running.add_argument("--replicates", type=int, default=30)
    running.add_argument("--calibration-replicates", type=int, default=32)
    running.add_argument("--freeze-steps", type=int, default=300)
    running.add_argument(
        "--persistent-local-beta",
        type=float,
        default=0.1,
        help="Compare Persistent free release with donor restore in the graft after freeze (0 disables)",
    )
    running.add_argument("--horizon", type=int, default=2000)
    running.add_argument("--seed", type=int, default=50000)
    running.add_argument(
        "--systems",
        nargs="+",
        choices=SYSTEMS,
        default=SYSTEMS,
        help="Models to record; completed replicas are skipped (default: both)",
    )
    running.set_defaults(handler=run)
    previewing = commands.add_parser(
        "preview", help="Inspect anatomical masks and complete donor footprints; no simulation"
    )
    previewing.set_defaults(handler=preview)
    plotting = commands.add_parser("plot", help="Regenerate plots from saved data; no simulation")
    plotting.set_defaults(handler=plot)
    final = commands.add_parser(
        "final-snapshots", help="Show every saved replica's final state, one figure per condition"
    )
    final.add_argument("--columns", type=int, default=6)
    final.set_defaults(handler=final_snapshots)
    baseline = commands.add_parser(
        "no-effect",
        help="IoU between original and composite target masks for every manipulation; no simulation",
    )
    baseline.add_argument("--output", default="results/experiment_3/no_effect_iou.csv")
    baseline.set_defaults(handler=no_effect)
    for sub in (training, running, previewing, plotting, final, baseline):
        sub.add_argument("--morphologies", nargs="+", choices=MORPHOLOGIES, default=MORPHOLOGIES)
    for sub in (training, running, previewing, baseline):
        sub.add_argument("--data-dir", default="data")
    for sub in (training, running):
        sub.add_argument("--checkpoint-root", default="checkpoints")
        sub.add_argument("--checkpoint-tag", default="default")
        sub.add_argument("--device", default="auto")
    for sub in (running, previewing, plotting, final):
        sub.add_argument("--output-root", default=None)
        sub.add_argument("--manipulation", choices=MANIPULATIONS, default="transplant")
    for sub in (running, plotting):
        sub.add_argument("--snapshot-replicates", type=int, default=3)
    args = parser.parse_args()
    if hasattr(args, "manipulation") and args.output_root is None:
        args.output_root = str(Path("reports/experiment_3") / args.manipulation)
    if getattr(args, "snapshot_replicates", 0) < 0:
        parser.error("snapshot-replicates cannot be negative")
    if getattr(args, "columns", 1) < 1:
        parser.error("columns must be positive")
    with threadpool_limits(limits=1):
        args.handler(args)


if __name__ == "__main__":
    main()
