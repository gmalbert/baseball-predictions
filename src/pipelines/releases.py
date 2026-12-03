"""Immutable Parquet bundles: one verified pointer defines a complete release.

Readers resolve the pointer once, then keep that release handle for their
entire request. A failed writer leaves the previous pointer intact. Directory
fsync is best effort on platforms that support it; production storage needs
a separate power-loss recovery rehearsal.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

import pandas as pd

from src.models.manifest import sha256_file


def _safe_name(name: str) -> str:
    if Path(name).name != name or not name or name in {".", ".."} or any(c in name for c in ":/\\"):
        raise ValueError("Artifact names must be simple filenames")
    return name


def _sync_directory(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    payload = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


@dataclass(frozen=True)
class Release:
    directory: Path
    manifest: dict[str, Any]

    @property
    def release_id(self) -> str:
        return str(self.manifest["release_id"])

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self.manifest["metadata"])

    def read_table(self, name: str) -> pd.DataFrame:
        name = _safe_name(name)
        entry = self.manifest["files"].get(name)
        if entry is None:
            raise KeyError(f"Artifact not in release: {name}")
        path = self.directory / name
        if path.resolve().parent != self.directory.resolve():
            raise ValueError(f"Artifact escapes release: {name}")
        if sha256_file(path) != entry["sha256"]:
            raise ValueError(f"Artifact checksum mismatch: {name}")
        frame = pd.read_parquet(path)
        if len(frame) != entry["rows"] or list(frame.columns) != entry["columns"]:
            raise ValueError(f"Artifact contract mismatch: {name}")
        return frame

    def verify(self) -> None:
        for name in self.manifest["files"]:
            self.read_table(name)


def _load_release(root: Path, release_id: str, manifest_sha256: str | None = None) -> Release:
    if re.fullmatch(r"[0-9a-f]{32}", release_id) is None:
        raise ValueError("Invalid release ID")
    directory = root / "releases" / release_id
    # Reject symlink/junction traversal outside the configured bundle store.
    if not directory.resolve().is_relative_to((root / "releases").resolve()):
        raise ValueError("Release directory escapes store")
    manifest_path = directory / "manifest.json"
    if manifest_path.resolve().parent != directory.resolve():
        raise ValueError("Manifest escapes release")
    if manifest_sha256 and sha256_file(manifest_path) != manifest_sha256:
        raise ValueError("Manifest checksum mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["release_id"] != release_id or manifest["format_version"] != 1:
        raise ValueError("Invalid release manifest")
    content_hash = hashlib.sha256(
        json.dumps(
            {
                "files": manifest["files"],
                "metadata": manifest["metadata"],
            },
            sort_keys=True,
            allow_nan=False,
        ).encode()
    ).hexdigest()
    if manifest["content_sha256"] != content_hash:
        raise ValueError("Release content identity mismatch")
    return Release(directory, manifest)


def current_release(root: Path) -> Release:
    pointer = json.loads((root / "current.json").read_text(encoding="utf-8"))
    return _load_release(root, pointer["release_id"], pointer["manifest_sha256"])


def activate_release(root: Path, release_id: str) -> Release:
    """Verified activation/rollback; concurrent activations are last-writer-wins."""
    release = _load_release(root, release_id)
    release.verify()
    temporary = root / f".current-{uuid4().hex}.json"
    try:
        _write_json(
            temporary,
            {
                "release_id": release_id,
                "manifest_sha256": sha256_file(release.directory / "manifest.json"),
            },
        )
        os.replace(temporary, root / "current.json")
        _sync_directory(root)
    finally:
        temporary.unlink(missing_ok=True)
    return release


def publish_release(
    root: Path,
    frames: dict[str, pd.DataFrame],
    *,
    metadata: dict[str, Any],
    validate: Callable[[Release], None] | None = None,
) -> Release:
    """Publish all artifacts together; failed builds never change current.json."""
    if not frames:
        raise ValueError("A release needs artifacts")
    for name in frames:
        if not _safe_name(name).endswith(".parquet"):
            raise ValueError("Release artifacts must be Parquet tables")
    release_id = uuid4().hex
    directory = root / "releases" / release_id
    directory.mkdir(parents=True, exist_ok=False)
    files: dict[str, Any] = {}
    # Leave failed, unreferenced directories for inspection/recovery. No reader
    # discovers releases by directory order or sees a partly written release.
    for name, frame in frames.items():
        path = directory / name
        frame.to_parquet(path, index=False)
        # Windows _commit requires a writable descriptor, even after PyArrow
        # has closed its writer. Reopen without truncating the completed file.
        with path.open("r+b") as handle:
            os.fsync(handle.fileno())
        files[name] = {
            "sha256": sha256_file(path),
            "rows": len(frame),
            "columns": list(frame.columns),
        }
    manifest = {
        "format_version": 1,
        "release_id": release_id,
        "files": files,
        "metadata": metadata,
    }
    # Content identity is stable across publication attempts (unlike release ID).
    manifest["content_sha256"] = hashlib.sha256(
        json.dumps({"files": files, "metadata": metadata}, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    _write_json(directory / "manifest.json", manifest)
    if validate is not None:
        validate(_load_release(root, release_id))
    _sync_directory(directory)
    _sync_directory(directory.parent)
    return activate_release(root, release_id)
