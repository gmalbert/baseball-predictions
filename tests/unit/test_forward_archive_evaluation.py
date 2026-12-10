from datetime import timedelta
from zipfile import ZipFile

import pandas as pd

from scripts.weekly_rebuild_inputs import restore_archive, sha256_file
from src.evaluation.forward import evaluate_archive
from src.pipelines.releases import current_release


def test_archive_evaluation_reports_real_holdout_without_profit_or_promotion(tmp_path):
    archive = tmp_path / "archive"
    archive.mkdir()
    dates = pd.date_range("2026-04-01T16:00Z", periods=100)
    games, facts, outcomes = [], [], []
    for index, cutoff in enumerate(dates):
        home, away = (5, 2) if index % 2 else (2, 5)
        ident = f"g{index}"
        games.append(
            {"game_id": ident, "home_team_id": "H", "away_team_id": "A", "decided_at": cutoff}
        )
        completed = cutoff.to_pydatetime() + timedelta(hours=8)
        outcomes.append(
            {"game_id": ident, "home_runs": home, "away_runs": away, "completed_at": completed}
        )
        for team, runs_for, runs_against in (("H", home, away), ("A", away, home)):
            facts.append(
                {
                    "game_id": ident,
                    "team_id": team,
                    "event_time": completed,
                    "available_at": completed + timedelta(hours=1),
                    "runs_for": runs_for,
                    "runs_against": runs_against,
                }
            )
    for name, records in (("games", games), ("result_facts", facts), ("outcomes", outcomes)):
        pd.DataFrame(records).to_parquet(archive / f"{name}.parquet", index=False)
    bundle = tmp_path / "archive.zip"
    with ZipFile(bundle, "w") as zip_file:
        for parquet in archive.glob("*.parquet"):
            zip_file.write(parquet, arcname=parquet.name)
    restored = tmp_path / "restored"
    restore_archive(bundle, restored, sha256_file(bundle))
    output = tmp_path / "evaluation"
    report = evaluate_archive(
        archive_root=restored,
        output_root=output,
        source_commit="synthetic_fixture",
        min_year=2026,
        max_year=2026,
    )
    assert current_release(output / "reports").release_id == report.release_id
    models = report.read_table("models.parquet").set_index("model")
    assert models.loc["moneyline", "status"] == "research"
    assert models.loc["moneyline", "final_test_rows"] == 15
    assert models.loc["totals", "status"] == models.loc["spread", "status"] == "unavailable"
    assert "roi" not in models and "profit_units" not in models
    assert report.metadata["promotion_status"] == "unpromoted"
    assert report.metadata["coverage_status"] == "complete_season_gate_not_yet_verified"
    final = report.read_table("moneyline_final_test.parquet")
    assert final.decided_at.min() == dates[85]
    assert final.probability.between(0, 1).all()
