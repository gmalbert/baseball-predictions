import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pytest

from src.pipelines.releases import activate_release, current_release, publish_release


def publish(root, value):
    return publish_release(
        root,
        {
            "forecasts.parquet": pd.DataFrame({"generation": [value]}),
            "decisions.parquet": pd.DataFrame({"generation": [value]}),
        },
        metadata={"value": value},
    )


def test_pinned_reader_never_sees_mixed_generations_and_rollback(tmp_path):
    first = publish(tmp_path, 1)
    pinned = current_release(tmp_path)
    second = publish(tmp_path, 2)
    assert pinned.read_table("decisions.parquet").generation.iloc[0] == 1
    assert current_release(tmp_path).read_table("forecasts.parquet").generation.iloc[0] == 2
    assert first.release_id != second.release_id
    activate_release(tmp_path, first.release_id)
    assert current_release(tmp_path).metadata == {"value": 1}


def test_partial_write_failure_preserves_previous_release(tmp_path, monkeypatch):
    first = publish(tmp_path, 1)
    real_write = pd.DataFrame.to_parquet

    def fail_on_decisions(frame, path, **kwargs):
        if Path(path).name == "decisions.parquet":
            raise OSError("Injected writer failure")
        return real_write(frame, path, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail_on_decisions)
    with pytest.raises(OSError, match="Injected"):
        publish(tmp_path, 2)
    assert current_release(tmp_path).release_id == first.release_id


def test_corruption_and_unsafe_names_fail_closed(tmp_path):
    release = publish(tmp_path, 1)
    (release.directory / "forecasts.parquet").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        release.read_table("forecasts.parquet")
    with pytest.raises(ValueError):
        publish_release(tmp_path, {"../escape.parquet": pd.DataFrame()}, metadata={})
    with pytest.raises(ValueError, match="Invalid release ID"):
        activate_release(tmp_path, "../escape")


def test_concurrent_publishers_produce_complete_releases(tmp_path):
    publish(tmp_path, 0)
    with ThreadPoolExecutor(max_workers=4) as pool:
        releases = list(pool.map(lambda value: publish(tmp_path, value), range(1, 9)))
    assert len({r.release_id for r in releases}) == 8
    for release in releases + [current_release(tmp_path)]:
        release.verify()
        a = release.read_table("forecasts.parquet").generation.iloc[0]
        b = release.read_table("decisions.parquet").generation.iloc[0]
        assert a == b == release.metadata["value"]


def test_failed_semantic_validation_preserves_previous_pointer(tmp_path):
    first = publish(tmp_path, 1)

    def reject(release):
        assert release.read_table("forecasts.parquet").generation.iloc[0] == 2
        raise ValueError("Injected semantic validation failure")

    with pytest.raises(ValueError, match="semantic validation"):
        publish_release(
            tmp_path,
            {"forecasts.parquet": pd.DataFrame({"generation": [2]})},
            metadata={"value": 2},
            validate=reject,
        )
    assert current_release(tmp_path).release_id == first.release_id


def test_activation_rechecks_manifest_content_identity(tmp_path):
    release = publish(tmp_path, 1)
    path = release.directory / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["metadata"]["value"] = 99
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="content identity"):
        activate_release(tmp_path, release.release_id)
