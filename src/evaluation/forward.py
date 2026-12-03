"""Archive-backed research evaluation; no promotion or simulated-price ROI."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features.training_matrix import TEAM_FORM_FEATURES
from src.models.features import build_model_features
from src.models.manifest import LoadedModel
from src.models.training import chronological_partition, train_calibrated_bundle
from src.pipelines.releases import publish_release

ROOT = Path(__file__).resolve().parents[2]


def evaluate_archive(
    *,
    archive_root: Path,
    output_root: Path,
    source_commit: str,
    min_year: int = 2020,
    max_year: int = datetime.now(UTC).year,
):
    frame = build_model_features(min_year, max_year, archive_root=archive_root)
    experiment_id = uuid4().hex
    report_rows, artifacts = [], {}
    definitions = (
        ("moneyline", "home_win", "moneyline_full_game", []),
        ("spread", "home_cover", "run_line_full_game", ["home_point"]),
        ("totals", "went_over", "total_full_game", ["total_line"]),
    )
    for name, target, market, extra in definitions:
        columns = TEAM_FORM_FEATURES + extra
        eligible = frame.dropna(subset=[target, *columns]).copy()
        exclusion_count = len(frame) - len(eligible)
        if eligible.empty:
            report_rows.append(
                {
                    "model": name,
                    "status": "unavailable",
                    "reason": "no_matching_targets",
                    "excluded_rows": exclusion_count,
                }
            )
            continue
        eligible[target] = eligible[target].astype(int)
        try:
            partition = chronological_partition(eligible, date_col="decided_at")
        except ValueError as error:
            report_rows.append(
                {
                    "model": name,
                    "status": "unavailable",
                    "reason": str(error),
                    "excluded_rows": exclusion_count,
                }
            )
            continue
        bundle = train_calibrated_bundle(
            eligible,
            estimator_factory=lambda: make_pipeline(
                StandardScaler(), LogisticRegression(random_state=42)
            ),
            feature_columns=columns,
            target_column=target,
            date_column="decided_at",
            market_probability_column=None,
            output_dir=output_root / "models" / experiment_id,
            model_run_id=f"{name}_{experiment_id}",
            model_name="team_form_logistic",
            model_version="1",
            market_id=market,
            feature_set_version="team_form_asof_v1",
            data_schema_version="pit_archive_v1",
            source_commit=source_commit,
            dependency_lock=ROOT / "uv.lock",
        )
        loaded = LoadedModel(bundle.artifact_path, bundle.manifest_path, bundle.calibration_path)
        final = eligible.loc[partition.final_test].copy()
        final["probability"] = loaded.predict_probability(final)
        artifacts[f"{name}_final_test.parquet"] = final
        report_rows.append(
            {
                "model": name,
                "model_run_id": loaded.manifest.model_run_id,
                "status": "research",
                "excluded_rows": exclusion_count,
                "final_test_rows": len(final),
                "target_basis": "home_win"
                if name == "moneyline"
                else "offered_contract_conditional_nonpush",
                "calibration_method": bundle.calibration_method,
                **bundle.final_metrics,
                "constant_log_loss": bundle.baseline_metrics["constant"]["log_loss"],
            }
        )
    artifacts["models.parquet"] = pd.DataFrame(report_rows)
    return publish_release(
        output_root / "reports",
        artifacts,
        metadata={
            "experiment_id": experiment_id,
            "as_of_time": datetime.now(UTC).isoformat(),
            "status": "research",
            "feature_set_version": "team_form_asof_v1",
            "validation_definition": "chronological_fit_calibration_selection_final_test",
            "profitability_status": "unavailable_without_matching_execution_ledger",
            "coverage_status": "complete_season_gate_not_yet_verified",
            "promotion_status": "unpromoted",
            "min_year": min_year,
            "max_year": max_year,
            "source_commit": source_commit,
        },
    )
