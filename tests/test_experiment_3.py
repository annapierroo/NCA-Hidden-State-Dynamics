from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.ndimage import binary_dilation

from latent_nca.grafting import EDGE_CONTACT, graft_regions, transplant_plans
from scripts import experiment_3 as experiment


@pytest.mark.parametrize(
    "morphology,manipulation,wound,donor,shift",
    [
        ("gecko", "transplant", "leg", "tail", [-4, -13]),
        ("gecko", "transplant", "head", "leg", [-19, -8]),
        ("gecko", "transplant", "tail", "head", [25, 20]),
        ("planaria", "transplant", "head", "tail", [-21, -9]),
        ("planaria", "transplant", "tail", "head", [21, 9]),
        ("gecko", "insertion", "insertion_tail", "tail", [12, 7]),
        ("planaria", "insertion", "insertion_head", "head", [31, 9]),
    ],
)
def test_transplant_and_insertion_geometry(morphology, manipulation, wound, donor, shift):
    cfg = experiment.PairedRunSettings()
    path = Path(__file__).resolve().parents[1] / "data" / f"{morphology}.png"
    target = experiment.load_distill_target(path, cfg.target_size, cfg.padding)[0].numpy()
    regions, plans = experiment.plan_grafts(morphology, target, cfg, manipulation)
    plan = plans[wound]
    source = plan["source_yx"]
    destination = plan["destination_yx"]
    assert np.array_equal(source, np.argwhere(regions[donor]))
    assert np.array_equal(destination - source, np.broadcast_to(shift, source.shape))
    assert len(source) == int(plan["footprint"].sum())
    intact = (target[3] > cfg.alpha_threshold) & ~plan["wound"]
    assert not (plan["footprint"] & intact).any()
    assert (plan["footprint"] & binary_dilation(intact, structure=EDGE_CONTACT)).any()
    if manipulation == "insertion" and morphology == "gecko":
        assert destination[:, 0].min() == source[:, 0].max() + 1
    condition = next(
        c for c in experiment.build_conditions(plans, "growing_restore") if c.wound == wound
    )
    assert condition.reference == "donor"
    mature = torch.arange(16 * target.shape[1] * target.shape[2], dtype=torch.float32).reshape(
        1, 16, *target.shape[1:]
    )
    saved = mature.clone()
    state, (dest, values), reference = experiment.grafted_state_and_reference(
        mature, condition, plans
    )
    assert torch.equal(state[:, :4, ~plan["wound"]], saved[:, :4, ~plan["wound"]])
    assert torch.count_nonzero(state[:, :4, plan["wound"]]) == 0
    assert torch.equal(reference[:, :4], saved[:, :4])
    assert torch.equal(values, saved[0, 4:, source[:, 0], source[:, 1]])
    assert torch.equal(state[0, 4:, dest[:, 0], dest[:, 1]], values)
    assert torch.equal(reference[:, 4:, ~plan["footprint"]], saved[:, 4:, ~plan["footprint"]])
    assert torch.equal(reference[0, 4:, dest[:, 0], dest[:, 1]], values)
    assert torch.equal(mature, saved)


def test_planaria_insertion_matches_gecko_shared_edge_contact():
    cfg = experiment.PairedRunSettings()
    contacts = {}
    for morphology in ("gecko", "planaria"):
        path = Path(__file__).resolve().parents[1] / "data" / f"{morphology}.png"
        target = experiment.load_distill_target(path, cfg.target_size, cfg.padding)[0].numpy()
        _, plans = experiment.plan_grafts(morphology, target, cfg, "insertion")
        plan = next(iter(plans.values()))
        foreground = target[3] > cfg.alpha_threshold
        contact = plan["footprint"] & binary_dilation(foreground, structure=EDGE_CONTACT)
        np.testing.assert_array_equal(plan["contact_yx"], np.argwhere(contact))
        assert not (plan["footprint"] & foreground).any()
        contacts[morphology] = len(plan["contact_yx"])
    assert contacts == {"gecko": 2, "planaria": 2}


def test_insertion_local_reference_after_freeze_is_not_original_background():
    class AddOne:
        def __call__(self, state, update_probability):
            return state + 1

    mature = torch.full((1, 16, 4, 5), 2.0)
    destination = torch.tensor([[1, 2]])
    values = torch.full((12, 1), 9.0)
    cfg = experiment.PairedRunSettings()
    reference = mature.clone()
    reference[0, 4:, 1, 2:3] = values
    state = mature.clone()
    for step in (300, 301):
        result = experiment.advance(
            AddOne(),
            state,
            reference,
            "growing_restore",
            cfg,
            (destination, values),
            step,
            300,
        )
        expected = values if step == 300 else torch.lerp(state[0, 4:, 1, 2:3] + 1, values, 0.1)
        assert torch.equal(result[0, 4:, 1, 2:3], expected)
        assert torch.equal(result[:, :4], state[:, :4] + 1)
        assert torch.equal(
            result[0, 4:, 0, 0], torch.lerp(state[0, 4:, 0, 0] + 1, mature[0, 4:, 0, 0], 0.1)
        )
        state = result


def small_case():
    regions = {name: np.zeros((9, 9), dtype=bool) for name in ("head", "body", "tail")}
    regions["head"][1:3, 1:4] = True
    regions["body"][3:6, 3:6] = True
    regions["tail"][6, 5] = True
    plans = transplant_plans("planaria", regions)
    target = torch.zeros(1, 4, 9, 9)
    target[:, 3, np.logical_or.reduce(list(regions.values()))] = 1
    mature = torch.zeros(1, 16, 9, 9)
    mature[:, :4] = target
    regime = {
        "target_mse_max": 1000,
        "alpha_iou_min": 0,
        "area_ratio_min": 0,
        "area_ratio_max": 1000,
    }
    return plans, target, mature, regime


@pytest.mark.parametrize("system", experiment.SYSTEMS)
def test_simulation_switches_only_the_graft_reference_after_freeze(monkeypatch, system):
    class AddSmall:
        def __call__(self, state, update_probability):
            return state + 0.001

    plans, target, mature, regime = small_case()
    mature[:, 4:] = torch.arange(12 * 81).reshape(1, 12, 9, 9) / 100
    original = mature.clone()
    advance = experiment.advance
    calls = []

    def tracked(model, state, reference, system, cfg, frozen, step, freeze_steps, local_beta):
        if step in (3, 4):
            calls.append((step, reference.clone(), local_beta))
        return advance(model, state, reference, system, cfg, frozen, step, freeze_steps, local_beta)

    monkeypatch.setattr(experiment, "advance", tracked)
    result = experiment.simulate(
        AddSmall(), target, mature, system, plans, experiment.PairedRunSettings(), regime, 0, 4, 3
    )
    specs = experiment.build_conditions(plans, system)
    assert len(calls) == 2 * len(specs)
    for index, condition in enumerate(specs):
        initial, _, donor_reference = experiment.grafted_state_and_reference(
            mature, condition, plans
        )
        for step, reference, local_beta in calls[2 * index : 2 * index + 2]:
            expected = donor_reference if condition.reference == "donor" and step == 4 else mature
            assert torch.equal(reference, expected)
            assert local_beta == (0.1 if condition.reference == "donor_local" else 0.0)
        final = result["snapshots"][index, result["snapshot_steps"].tolist().index(4)]
        np.testing.assert_allclose(final, (initial[0, :4] + 0.004).numpy(), atol=1e-6)
    assert torch.equal(mature, original)


def test_rigid_transplant_copies_exact_vectors_and_extends_beyond_wound():
    plans, target, _, _ = small_case()
    mature = torch.arange(16 * 9 * 9, dtype=torch.float32).reshape(1, 16, 9, 9)
    original = mature.clone()
    condition = experiment.Condition("transplant", "Tail <- head", "tail", "head")
    state, (destination, values) = experiment.grafted_state(mature, condition, plans)
    plan = plans["tail"]
    source = plan["source_yx"]
    assert len(destination) == int(plan["footprint"].sum()) == len(source)
    assert len(source) > int(plan["wound"].sum())
    assert np.array_equal(
        destination.numpy() - source, np.broadcast_to(plan["translation_yx"], source.shape)
    )
    assert (plan["footprint"] & ~(target[0, 3].numpy() > 0.1)).any()
    assert torch.equal(values, original[0, 4:, source[:, 0], source[:, 1]])
    assert torch.equal(state[0, 4:, destination[:, 0], destination[:, 1]], values)
    assert torch.equal(mature, original)
    assert torch.equal(state[:, :4, ~plan["wound"]], original[:, :4, ~plan["wound"]])
    assert torch.count_nonzero(state[:, :4, plan["wound"]]) == 0
    divided = graft_regions(
        target[0].numpy(), "planaria", alpha_threshold=0.1, target_size=40, padding=16
    )
    assert np.array_equal(sum(mask.astype(int) for mask in divided.values()), target[0, 3].numpy())
    assert all(mask.any() for mask in divided.values())
    assert np.argwhere(divided["head"])[:, 0].mean() < np.argwhere(divided["tail"])[:, 0].mean()


def test_freeze_overrides_restore_for_exactly_300_updates_without_clamping_rgba():
    class AddOne:
        def __call__(self, state, update_probability):
            return state + 1

    cfg = experiment.PairedRunSettings()
    mature = torch.full((1, 16, 4, 5), 2.0)
    destination = torch.tensor([[1, 2], [2, 2]])
    values = torch.full((12, 2), 9.0)
    frozen = destination, values
    for system in experiment.SYSTEMS:
        state = mature.clone()
        for step in range(1, 301):
            previous = state.clone()
            state = experiment.advance(AddOne(), state, mature, system, cfg, frozen, step, 300)
            assert torch.equal(state[:, :4], previous[:, :4] + 1)
            assert torch.equal(state[0, 4:, destination[:, 0], destination[:, 1]], values)
            expected = previous[0, 4:, 0, 0] + 1
            if system == "growing_restore":
                expected = torch.lerp(expected, mature[0, 4:, 0, 0], 0.1)
            assert torch.equal(state[0, 4:, 0, 0], expected)
        released = experiment.advance(AddOne(), state, mature, system, cfg, frozen, 301, 300)
        expected = values + 1
        if system == "growing_restore":
            expected = torch.lerp(expected, torch.full_like(expected, 2), 0.1)
        assert torch.equal(released[0, 4:, destination[:, 0], destination[:, 1]], expected)
    assert torch.all(mature == 2)


def test_conditions_share_the_same_stochastic_update_masks():
    class RandomRule:
        def __init__(self):
            self.masks = []

        def __call__(self, state, update_probability):
            mask = torch.rand_like(state[:, :1]) < update_probability
            self.masks.append(mask.clone())
            return state + mask * 0.01

    plans, target, mature, regime = small_case()
    model = RandomRule()
    result = experiment.simulate(
        model, target, mature, "persistent", plans, experiment.PairedRunSettings(), regime, 0, 5, 3
    )
    assert np.isfinite(result["metrics"]).all()
    for start in range(5, len(model.masks), 5):
        assert all(
            torch.equal(a, b)
            for a, b in zip(model.masks[:5], model.masks[start : start + 5], strict=True)
        )


def test_hidden_nan_is_terminal_even_inside_a_frozen_footprint():
    class InvalidRule:
        def __call__(self, state, update_probability):
            result = state.clone()
            result[0, 0, 0, 0] += 1
            if state[0, 0, 0, 0] >= 1:
                result[0, 4, 6, 5] = float("nan")
            return result

    plans, target, mature, regime = small_case()
    result = experiment.simulate(
        InvalidRule(),
        target,
        mature,
        "growing_restore",
        plans,
        experiment.PairedRunSettings(),
        regime,
        0,
        5,
        3,
    )
    assert np.all(result["numerical_failure_step"] == 2)
    assert np.isfinite(result["metrics"][:, :2]).all()
    assert np.isnan(result["metrics"][:, 2:]).all()
    assert np.isnan(result["snapshots"][:, result["snapshot_steps"] >= 2]).all()


def test_donor_reference_changes_only_graft_hidden_and_not_wound_remainder():
    plans, target, mature, _ = small_case()
    mature[:, 4:] = torch.arange(12 * 81).reshape(1, 12, 9, 9) / 100
    saved = mature.clone()
    condition = experiment.build_conditions(plans, "growing_restore")[2]
    state, (destination, values), reference = experiment.grafted_state_and_reference(
        mature, condition, plans
    )
    footprint = plans[condition.wound]["footprint"]
    assert torch.equal(reference[:, 4:, ~footprint], saved[:, 4:, ~footprint])
    assert torch.equal(reference[:, :4], saved[:, :4])
    assert torch.equal(reference[0, 4:, destination[:, 0], destination[:, 1]], values)
    assert torch.equal(mature, saved)
    assert torch.count_nonzero(state[:, :4, plans[condition.wound]["wound"]]) == 0
    desired = experiment.composite_target(target[0].numpy(), condition, plans)
    assert np.array_equal(
        desired[:, destination[:, 0], destination[:, 1]],
        target[0].numpy()[
            :, plans[condition.wound]["source_yx"][:, 0], plans[condition.wound]["source_yx"][:, 1]
        ],
    )


def test_persistent_release_and_local_restore_are_paired_through_freeze():
    class RandomRule:
        def __init__(self):
            self.masks = []

        def __call__(self, state, update_probability):
            mask = torch.rand_like(state[:, :1]) < update_probability
            self.masks.append(mask.clone())
            return state + 0.01 * mask

    plans, target, mature, regime = small_case()
    mature[:, 4:] = torch.arange(12 * 81).reshape(1, 12, 9, 9) / 100
    specs = experiment.build_conditions(plans, "persistent")
    assert len(specs) == 5
    assert len(experiment.build_conditions(plans, "growing_restore")) == 3
    assert not any(c.name.startswith("erase_") for c in specs)
    model = RandomRule()
    result = experiment.simulate(
        model, target, mature, "persistent", plans, experiment.PairedRunSettings(), regime, 0, 5, 3
    )
    for index in (1, 3):
        assert np.array_equal(result["metrics"][index, :4], result["metrics"][index + 1, :4])
        assert np.array_equal(
            result["snapshots"][index, result["snapshot_steps"] <= 3],
            result["snapshots"][index + 1, result["snapshot_steps"] <= 3],
        )
    for start in range(5, len(model.masks), 5):
        assert all(
            torch.equal(a, b)
            for a, b in zip(model.masks[:5], model.masks[start : start + 5], strict=True)
        )


@pytest.mark.parametrize("extended", [False, True])
def test_unified_plots_and_csv_use_system_specific_conditions(tmp_path, extended):
    import json

    class AddSmall:
        def __call__(self, state, update_probability):
            return state + 0.001

    plans, target, mature, regime = small_case()
    cfg = experiment.PairedRunSettings()
    manifest = {
        "protocol": experiment.PROTOCOL,
        "signature": "test",
        "freeze_steps": 3,
        "model": {"recovery_patience": 2},
        "systems": list(experiment.SYSTEMS),
        "conditions": {
            system: [vars(c) for c in experiment.build_conditions(plans, system)]
            for system in experiment.SYSTEMS
        },
    }
    if extended:
        persistent_conditions = manifest["conditions"].pop("persistent")
        manifest["systems"] = ["growing_restore"]
        manifest["additional_systems"] = {
            "persistent": {"conditions": persistent_conditions, "signature": "persistent-test"}
        }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    for system in experiment.SYSTEMS:
        folder = tmp_path / system
        folder.mkdir()
        payload = experiment.simulate(
            AddSmall(), target, mature, system, plans, cfg, regime, 0, 5, 3
        )
        np.savez_compressed(
            folder / "replicate_000.npz",
            **payload,
            metadata=np.array(
                json.dumps(
                    {
                        "signature": experiment.recorded_systems(manifest)[system]["signature"],
                        "system": system,
                        "replicate": 0,
                    }
                )
            ),
        )
    experiment.plot_folder(tmp_path, snapshot_replicates=1)
    assert (tmp_path / "analysis/morphology_metrics.png").is_file()
    assert (tmp_path / "analysis/growing_restore/snapshots_replica_000.png").is_file()
    assert "final_composite_target_mse" in (tmp_path / "analysis/per_run_summary.csv").read_text()


def test_add_persistent_preserves_original_signature_and_growing_archive(tmp_path):
    import hashlib
    import json

    plans, _, _, _ = small_case()
    all_conditions = {
        system: [vars(c) for c in experiment.build_conditions(plans, system)]
        for system in experiment.SYSTEMS
    }
    original_spec = {
        "protocol": experiment.PROTOCOL,
        "model": {"seed": 50000},
        "geometry_sha256": "geometry",
        "horizon": 6000,
        "freeze_steps": 300,
        "systems": ["growing_restore"],
        "conditions": {"growing_restore": all_conditions["growing_restore"]},
    }
    signature = hashlib.sha256(json.dumps(original_spec, sort_keys=True).encode()).hexdigest()
    original = {**original_spec, "signature": signature, "implementation_sha256": "old-code"}
    before = json.dumps(original, sort_keys=True)
    calibration = tmp_path / "calibration.json"
    calibration.write_text('{"threshold": 0.1}')
    archive = tmp_path / "growing.npz"
    archive.write_bytes(b"Existing growing data must remain unchanged")
    requested = {
        **original_spec,
        "systems": ["persistent"],
        "conditions": {"persistent": all_conditions["persistent"]},
    }
    extended = experiment.extend_manifest(original, requested, all_conditions, calibration)
    assert json.dumps(original, sort_keys=True) == before
    assert extended["signature"] == signature
    assert extended["systems"] == ["growing_restore"]
    assert experiment.recorded_systems(extended)["growing_restore"]["signature"] == signature
    assert experiment.recorded_systems(extended)["persistent"]["signature"] != signature
    assert archive.read_bytes() == b"Existing growing data must remain unchanged"
    assert experiment.extend_manifest(extended, requested, all_conditions, calibration) == extended
    with pytest.raises(ValueError, match="horizon"):
        experiment.extend_manifest(
            extended, {**requested, "horizon": 2000}, all_conditions, calibration
        )
    calibration.write_text('{"threshold": 0.2}')
    with pytest.raises(ValueError, match="calibration"):
        experiment.extend_manifest(extended, requested, all_conditions, calibration)


@pytest.mark.parametrize("morphology,donor", [("gecko", "tail"), ("planaria", "head")])
def test_persistent_insertion_freezes_then_releases_without_restoration(morphology, donor):
    cfg = experiment.PairedRunSettings()
    path = Path(__file__).resolve().parents[1] / "data" / f"{morphology}.png"
    target = experiment.load_distill_target(path, cfg.target_size, cfg.padding)
    _, plans = experiment.plan_grafts(morphology, target[0].numpy(), cfg, "insertion")
    condition = experiment.build_conditions(plans, "persistent")[1]
    assert condition.reference == "original"
    mature = torch.zeros(1, 16, *target.shape[-2:])
    mature[:, :4] = target
    mature[:, 4:] = (
        torch.arange(12 * target.shape[-2] * target.shape[-1]).reshape(1, 12, *target.shape[-2:])
        / 100
    )
    state, frozen = experiment.grafted_state(mature, condition, plans)

    class AddOne:
        def __call__(self, state, update_probability):
            return state + 1

    held = experiment.advance(AddOne(), state, mature, "persistent", cfg, frozen, 300, 300)
    destination, values = frozen
    assert torch.equal(held[0, 4:, destination[:, 0], destination[:, 1]], values)
    released = experiment.advance(AddOne(), held, mature, "persistent", cfg, frozen, 301, 300)
    assert torch.equal(released, held + 1)


@pytest.mark.parametrize("manipulation", ["transplant", "insertion"])
@pytest.mark.parametrize("command", ["preview", "final-snapshots"])
def test_default_output_path_uses_the_manipulation_name(monkeypatch, manipulation, command):
    captured = []
    monkeypatch.setattr("sys.argv", ["experiment_3.py", command, "--manipulation", manipulation])
    monkeypatch.setattr(experiment, "preview", lambda args: captured.append(args))
    monkeypatch.setattr(experiment, "final_snapshots", lambda args: captured.append(args))
    experiment.main()
    assert Path(captured[0].output_root) == Path("reports/experiment_3") / manipulation


@pytest.mark.parametrize("has_final_snapshot", [True, False])
def test_final_snapshots_use_all_saved_replicas_without_replay(
    tmp_path, monkeypatch, has_final_snapshot
):
    import json
    from types import SimpleNamespace

    specs = [
        experiment.Condition("control", "Control"),
        experiment.Condition("insert_head", "Head"),
    ]
    folder = tmp_path / "planaria"
    source = folder / "persistent"
    source.mkdir(parents=True)
    signature = "saved-run"
    (folder / "manifest.json").write_text(
        json.dumps(
            {
                "horizon": 9,
                "signature": signature,
                "systems": ["persistent"],
                "conditions": {"persistent": [vars(condition) for condition in specs]},
            }
        )
    )
    for replica in (1, 3):
        frames = np.zeros((2, 2 if has_final_snapshot else 1, 4, 4, 5), np.float32)
        if has_final_snapshot:
            frames[:, -1, 0] = 0.2
            frames[:, -1, 3] = 1
            if replica == 3:
                frames[1, -1] = np.nan
        np.savez_compressed(
            source / f"replicate_{replica:03d}.npz",
            metadata=np.array(
                json.dumps({"signature": signature, "system": "persistent", "replicate": replica})
            ),
            condition_names=np.array([condition.name for condition in specs]),
            snapshot_steps=np.array([0, 9] if has_final_snapshot else [0]),
            snapshots=frames,
            numerical_failure_step=np.array([-1, 5 if replica == 3 else -1]),
        )
    (source / "replicate_007.json").write_text(
        json.dumps({"signature": signature, "system": "persistent", "replicate": 7})
    )
    from latent_nca import plotting

    monkeypatch.setattr(experiment, "advance", lambda *a, **k: pytest.fail("Unexpected replay"))
    captured = []
    save = plotting.save_figure

    def inspect(figure, path):
        assert [axis.get_title() for axis in figure.axes[:3]] == [
            "Replica 001",
            "Replica 003",
            "Replica 007",
        ]
        np.testing.assert_allclose(
            figure.axes[0].images[0].get_array()[0, 0], [0.2, 0, 0], rtol=1e-6
        )
        assert not figure.axes[2].images
        if "insert_head" in path.name:
            assert not figure.axes[1].images
        captured.append(path)
        save(figure, path)

    monkeypatch.setattr(plotting, "save_figure", inspect)
    args = SimpleNamespace(output_root=tmp_path, morphologies=["planaria"], columns=2)
    if not has_final_snapshot:
        with pytest.raises(ValueError, match="saved final snapshot at t=9"):
            experiment.final_snapshots(args)
        assert not captured
        return
    experiment.final_snapshots(args)
    assert [path.name for path in captured] == [
        "final_t9__control.png",
        "final_t9__insert_head.png",
    ]
    assert all(path.is_file() for path in captured)
