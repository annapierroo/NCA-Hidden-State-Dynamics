import errno
from argparse import Namespace

import numpy as np
import pytest

from latent_nca import artifacts


def test_save_npz_rejects_low_disk_space_without_changing_archive(tmp_path, monkeypatch):
    path = tmp_path / "trajectories.npz"
    path.write_bytes(b"existing archive")
    monkeypatch.setattr(artifacts.shutil, "disk_usage", lambda _: Namespace(free=0))
    with pytest.raises(OSError, match="Insufficient disk space") as caught:
        artifacts.save_npz(path, values=np.zeros(4))
    assert caught.value.errno == errno.ENOSPC
    assert path.read_bytes() == b"existing archive"
    assert not path.with_suffix(".tmp.npz").exists()


def test_save_npz_cleans_partial_write_and_preserves_archive(tmp_path, monkeypatch):
    path = tmp_path / "trajectories.npz"
    path.write_bytes(b"existing archive")
    monkeypatch.setattr(artifacts.shutil, "disk_usage", lambda _: Namespace(free=1024**3))

    def interrupted_save(temporary, **payload):
        temporary.write_bytes(b"partial write")
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(artifacts.np, "savez_compressed", interrupted_save)
    with pytest.raises(OSError, match="unsaved replica must be repeated") as caught:
        artifacts.save_npz(path, values=np.zeros(4))
    assert caught.value.errno == errno.ENOSPC
    assert path.read_bytes() == b"existing archive"
    assert not path.with_suffix(".tmp.npz").exists()


def test_save_json_is_strict_and_leaves_no_temporary_file(tmp_path):
    path = tmp_path / "metadata.json"
    artifacts.save_json(path, {"value": 1.5})
    assert artifacts.read_json(path) == {"value": 1.5}
    with pytest.raises(ValueError):
        artifacts.save_json(path, {"value": float("nan")})
    assert artifacts.read_json(path) == {"value": 1.5}
    assert sorted(item.name for item in tmp_path.iterdir()) == ["metadata.json"]
