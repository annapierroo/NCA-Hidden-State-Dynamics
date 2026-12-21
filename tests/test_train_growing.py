import sys
from pathlib import Path

import pytest

from latent_nca.artifacts import file_sha256, read_json, save_json
from scripts import train_growing as script

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def run_script(tmp_path, monkeypatch):
    """Run the CLI from a temporary folder with both trainers replaced by mocks."""
    monkeypatch.chdir(tmp_path)
    calls = []

    def fake_trainer(name):
        def train(model, target, config, checkpoint_path, log_path):
            calls.append((name, checkpoint_path))
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            checkpoint_path.write_text("new model")
            log_path.write_text("new loss")

        return train

    monkeypatch.setattr(script, "train_growing", fake_trainer("growing"))
    monkeypatch.setattr(script, "train_persistent", fake_trainer("persistent"))

    def run(mode, *arguments):
        config = ROOT / "configs" / f"{mode}.yaml"
        argv = ["train_growing", "--config", str(config), "--data-dir", str(ROOT / "data")]
        monkeypatch.setattr(sys, "argv", [*argv, "--device", "cpu", *arguments])
        script.main()

    run.calls = calls
    return run


@pytest.mark.parametrize("mode", ["growing", "persistent"])
def test_default_output_folder_follows_the_configured_mode(run_script, tmp_path, mode):
    run_script(mode, "--morphologies", "gecko")
    folder = Path("checkpoints") / mode / "gecko"
    assert run_script.calls == [(mode, folder / "model.pt")]
    written = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*") if path.is_file())
    assert written == [folder / name for name in sorted(script.OUTPUT_FILES)]


@pytest.mark.parametrize("name", ["model.pt", "loss.txt", "training_metadata.json"])
def test_existing_file_blocks_every_morphology_before_training(run_script, tmp_path, capsys, name):
    existing = tmp_path / "output" / "butterfly" / name
    existing.parent.mkdir(parents=True)
    existing.write_text("old")
    with pytest.raises(SystemExit) as caught:
        run_script("growing", "--output-dir", "output", "--morphologies", "gecko", "butterfly")
    assert caught.value.code != 0
    message = capsys.readouterr().err
    assert str(Path("output") / "butterfly" / name) in message
    assert "--overwrite" in message
    assert run_script.calls == []
    assert existing.read_text() == "old"
    assert not (tmp_path / "output" / "gecko").exists()


def test_overwrite_replaces_existing_files(run_script, tmp_path):
    folder = tmp_path / "output" / "gecko"
    folder.mkdir(parents=True)
    for name in ("model.pt", "loss.txt"):
        (folder / name).write_text("old")
    run_script("growing", "--output-dir", "output", "--morphologies", "gecko", "--overwrite")
    assert len(run_script.calls) == 1
    assert (folder / "model.pt").read_text() == "new model"
    assert (folder / "loss.txt").read_text() == "new loss"


@pytest.mark.parametrize("mode", ["growing", "persistent"])
def test_overwrite_refreshes_the_training_metadata(run_script, tmp_path, mode):
    folder = tmp_path / "output" / "gecko"
    folder.mkdir(parents=True)
    (folder / "model.pt").write_text("old")
    stale = {"seed": 0, "checkpoint_sha256": file_sha256(folder / "model.pt"), "obsolete": True}
    save_json(folder / "training_metadata.json", stale)
    arguments = ("--output-dir", "output", "--morphologies", "gecko", "--seed", "7")

    with pytest.raises(SystemExit):
        run_script(mode, *arguments)
    assert read_json(folder / "training_metadata.json") == stale

    run_script(mode, *arguments, "--overwrite")
    metadata = read_json(folder / "training_metadata.json")
    assert "obsolete" not in metadata
    assert metadata["checkpoint_sha256"] == file_sha256(folder / "model.pt")
    assert metadata["checkpoint_sha256"] != stale["checkpoint_sha256"]
    assert metadata["target_sha256"] == file_sha256(ROOT / "data" / "gecko.png")
    assert metadata["training"]["mode"] == mode
    assert (metadata["seed"], metadata["device"]) == (7, "cpu")


def test_interrupted_overwrite_leaves_no_outdated_metadata(run_script, tmp_path, monkeypatch):
    folders = {name: tmp_path / "output" / name for name in ("gecko", "butterfly", "spider")}
    for folder in folders.values():
        folder.mkdir(parents=True)
        (folder / "model.pt").write_text("old")
        save_json(folder / "training_metadata.json", {"obsolete": True})
    complete_training = script.train_growing

    def interrupted_training(model, target, config, checkpoint_path, log_path):
        if checkpoint_path.parent.name == "butterfly":
            assert not checkpoint_path.with_name("training_metadata.json").exists()
            checkpoint_path.write_text("new model")
            raise RuntimeError("training interrupted")
        complete_training(model, target, config, checkpoint_path, log_path)

    monkeypatch.setattr(script, "train_growing", interrupted_training)
    with pytest.raises(RuntimeError, match="training interrupted"):
        run_script("growing", "--output-dir", "output", "--overwrite", "--morphologies", *folders)
    finished = read_json(folders["gecko"] / "training_metadata.json")
    assert finished["checkpoint_sha256"] == file_sha256(folders["gecko"] / "model.pt")
    assert not (folders["butterfly"] / "training_metadata.json").exists()
    # Not reached: its weights and metadata still belong together.
    assert (folders["spider"] / "model.pt").read_text() == "old"
    assert read_json(folders["spider"] / "training_metadata.json") == {"obsolete": True}
