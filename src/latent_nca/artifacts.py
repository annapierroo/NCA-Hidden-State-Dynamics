"""Reading and writing experiment outputs.

Writers go through a temporary file and an atomic rename, so an interrupted run never leaves a
truncated archive in place of a completed one.
"""

from __future__ import annotations

import csv
import errno
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_FREE_SPACE = 256 * 1024**2
# Headroom for incompressible data and ZIP overhead when writing compressed archives.
NPZ_HEADROOM = 64 * 1024**2


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: str | Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    fieldnames = list(dict.fromkeys(field for row in rows for field in row))
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except OSError as error:
        # Files kept in cloud storage can time out until they are downloaded locally.
        if error.errno in (errno.ECANCELED, errno.ETIMEDOUT):
            error.add_note(f"Download this file locally before retrying: {path.resolve()}")
        raise


def save_json(path: Path, payload: object) -> None:
    """Write strict JSON (no NaN or infinity) atomically."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def require_disk_space(path: Path, required_bytes: int = DEFAULT_FREE_SPACE) -> None:
    free = shutil.disk_usage(path.parent).free
    if free < required_bytes:
        raise OSError(
            errno.ENOSPC,
            f"Insufficient disk space: {free / 1024**2:.0f} MiB free, "
            f"at least {required_bytes / 1024**2:.0f} MiB required. "
            "Free space and rerun the same command; completed replicas will be skipped.",
            str(path),
        )


def save_npz(path: Path, **payload) -> None:
    """Write a compressed archive atomically, checking free space before touching ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    required_bytes = sum(np.asarray(value).nbytes for value in payload.values()) + NPZ_HEADROOM
    require_disk_space(path, required_bytes)
    temporary = path.with_suffix(".tmp.npz")
    try:
        np.savez_compressed(temporary, **payload)
        temporary.replace(path)
    except OSError as error:
        if error.errno == errno.ENOSPC:
            raise OSError(
                errno.ENOSPC,
                "Disk filled while saving. Free space and rerun the same command; "
                "completed replicas are unchanged, but the unsaved replica must be repeated.",
                str(path),
            ) from error
        raise
    finally:
        temporary.unlink(missing_ok=True)


__all__ = [
    "file_sha256",
    "read_json",
    "require_disk_space",
    "save_json",
    "save_npz",
    "write_csv",
]
