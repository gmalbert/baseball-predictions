from zipfile import ZipFile

import pytest

from scripts import weekly_rebuild_inputs as inputs


@pytest.fixture
def mlb_calendar():
    return {
        "seasons": [
            {
                "seasonId": "2026",
                "springStartDate": "2026-02-20",
                "regularSeasonStartDate": "2026-03-25",
                "regularSeasonEndDate": "2026-09-27",
                "seasonEndDate": "2026-10-28",
                "postSeasonEndDate": "2026-10-28",
            }
        ]
    }


@pytest.mark.parametrize(
    ("day", "is_active"),
    [
        ("2026-02-25", False),
        ("2026-03-24", False),
        ("2026-03-25", True),
        ("2026-07-13", True),
        ("2026-10-28", True),
        ("2026-10-29", False),
        ("2026-12-07", False),
    ],
)
def test_season_gate_writes_workflow_output(mlb_calendar, monkeypatch, tmp_path, day, is_active):
    output = tmp_path / "outputs"
    monkeypatch.setattr(
        inputs, "fetch_season_window", lambda year: inputs.season_window(mlb_calendar, year)
    )
    monkeypatch.setattr(
        "sys.argv",
        ["weekly_rebuild_inputs.py", "season", "--date", day, "--github-output", str(output)],
    )
    inputs.main()
    assert output.read_text() == f"in_season={str(is_active).lower()}\n"


def test_unavailable_calendar_does_not_enable_training(mlb_calendar):
    mlb_calendar["seasons"][0].pop("regularSeasonStartDate")
    with pytest.raises(KeyError, match="regularSeasonStartDate"):
        inputs.season_window(mlb_calendar, 2026)


def pack(bundle, filenames):
    with ZipFile(bundle, "w") as archive:
        for filename in sorted(filenames):
            archive.writestr(filename, filename)


def test_restore_accepts_verified_archive_and_refuses_overwrite(tmp_path):
    bundle = tmp_path / "archive.zip"
    pack(bundle, inputs.ARCHIVE_ALLOWED)
    output = tmp_path / "data" / "archives" / "point_in_time"
    inputs.restore_archive(bundle, output, inputs.sha256_file(bundle))
    assert {file.name for file in output.iterdir()} == inputs.ARCHIVE_ALLOWED
    with pytest.raises(ValueError, match="refusing to overwrite"):
        inputs.restore_archive(bundle, output, inputs.sha256_file(bundle))


@pytest.mark.parametrize(
    "members",
    [
        {"games.parquet", "result_facts.parquet"},
        inputs.ARCHIVE_REQUIRED | {"../intruder"},
        inputs.ARCHIVE_REQUIRED | {"results.csv"},
    ],
)
def test_restore_rejects_incomplete_or_unexpected_members(tmp_path, members):
    bundle = tmp_path / "archive.zip"
    pack(bundle, members)
    output = tmp_path / "restore"
    with pytest.raises(ValueError, match="Archive must contain"):
        inputs.restore_archive(bundle, output, inputs.sha256_file(bundle))
    assert not output.exists()
    assert not (tmp_path / "intruder").exists()


def test_restore_rejects_checksum_mismatch(tmp_path):
    bundle = tmp_path / "archive.zip"
    pack(bundle, inputs.ARCHIVE_REQUIRED)
    output = tmp_path / "restore"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        inputs.restore_archive(bundle, output, "0" * 64)
    assert not output.exists()
