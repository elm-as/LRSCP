"""End-to-end CLI orchestrator for LRSCP: loss reserving on CAS Schedule P, 1997 estimates vs realized outcomes."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

from src.core.lrscp_config import LINES, METHOD_NAMES, OUTCOME_BASIS, LrscpPipelineConfig
from src.core.lrscp_contracts import LrscpVisualizationPayload
from src.evaluation.reserve_evaluation import ALL_LINES, build_lrscp_evaluation_report
from src.features.triangle_builder import select_triangles
from src.ingestion.schedule_p_loader import load_schedule_p
from src.modeling.reserve_estimators import estimate_all_reserves
from src.visualization.lrscp_plotly_dashboard import generate_lrscp_dashboard
from src.visualization.lrscp_static_figures import FIGURE_FILES, render_lrscp_figures


def _pick(frame, key: tuple[str, str], column: str) -> float:
    """One value from a table indexed by (line, method)."""
    line, method = key
    row = frame[(frame["line"] == line) & (frame["method"] == method)]
    return float(row[column].iloc[0])


def _serialize_results(payload: LrscpVisualizationPayload, config: LrscpPipelineConfig, n_records: int) -> dict:
    """Serialize the sample, accuracy, calibration, paired tests, and per-triangle totals."""
    evaluation, estimates = payload.evaluation, payload.estimates
    accuracy, calibration = evaluation.accuracy_df, evaluation.calibration_df
    triangles = payload.selection.triangles
    return {
        "project": "LRSCP",
        "dataset": {
            "source": "CAS Loss Reserving Database (Meyers and Shi, 2011): NAIC Schedule P, accident years 1988-1997",
            "records": n_records,
            "triangles": len(triangles),
            "triangles_by_line": {stem: sum(t.line == stem for t in triangles) for stem in LINES},
            "exclusions": payload.selection.exclusions.to_dict(orient="records"),
            "net_earned_premium_1988_1997_musd": round(sum(float(t.premium.sum()) for t in triangles) / 1e3, 1),
            "outcome_basis": OUTCOME_BASIS,
        },
        "primary_kpis": {
            "incurred_cl_median_abs_error_pct": _pick(accuracy, (ALL_LINES, METHOD_NAMES[2]), "median_abs_error_pct"),
            "paid_cl_median_abs_error_pct": _pick(accuracy, (ALL_LINES, METHOD_NAMES[1]), "median_abs_error_pct"),
            "lgbm_median_abs_error_pct": _pick(accuracy, (ALL_LINES, METHOD_NAMES[4]), "median_abs_error_pct"),
            "booked_aggregate_redundancy_pct": _pick(accuracy, (ALL_LINES, METHOD_NAMES[0]), "aggregate_error_pct"),
            "incurred_cl_aggregate_error_pct": _pick(accuracy, (ALL_LINES, METHOD_NAMES[2]), "aggregate_error_pct"),
            "paid_cl_aggregate_error_pct": _pick(accuracy, (ALL_LINES, METHOD_NAMES[1]), "aggregate_error_pct"),
            "mack_90_coverage_pct": _pick(calibration, (ALL_LINES, "Mack, paid"), "coverage_pct"),
            "odp_90_coverage_pct": _pick(calibration, (ALL_LINES, "ODP bootstrap, paid"), "coverage_pct"),
            "odp_below_5th_percentile_pct": _pick(calibration, (ALL_LINES, "ODP bootstrap, paid"), "below_low_pct"),
        },
        "accuracy": accuracy.to_dict(orient="records"),
        "interval_calibration": calibration.to_dict(orient="records"),
        "paired_vs_paid_chain_ladder": evaluation.paired_df.to_dict(orient="records"),
        "closest_method_share": evaluation.winner_df.to_dict(orient="records"),
        "accident_year_errors": evaluation.year_error_df[evaluation.year_error_df["line"] == ALL_LINES].to_dict(orient="records"),
        "lightgbm_feature_gain_pct": estimates.lgbm_importance.to_dict(),
        "hyperparameters": asdict(config.model),
        "figures": list(FIGURE_FILES),
    }


def execute_lrscp_pipeline(config: LrscpPipelineConfig) -> dict:
    """Run all five LRSCP stages and export JSON, PNG, and HTML artifacts."""
    print("[1/5] Loading the six CAS Schedule P lines (accident years 1988-1997, lags 1-10)...")
    records = load_schedule_p(config.paths.raw_dir)

    print("[2/5] Building 10x10 squares and applying data-quality checks...")
    selection = select_triangles(records)

    print("[3/5] Booked, chain-ladder paid and incurred, Cape Cod, pooled LightGBM, Mack and ODP bootstrap...")
    estimates = estimate_all_reserves(selection, config.model)

    print("[4/5] Scoring against outcomes at lag 10, interval calibration, figures and dashboard...")
    evaluation = build_lrscp_evaluation_report(estimates, config.model)
    payload = LrscpVisualizationPayload(selection=selection, estimates=estimates, evaluation=evaluation)
    render_lrscp_figures(payload, config.theme, config.paths.images_dir)
    generate_lrscp_dashboard(payload, config.theme, config.paths.dashboard_html_path)

    print("[5/5] Serializing artifacts/results.json...")
    output = _serialize_results(payload, config, len(records))
    config.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    config.paths.results_json_path.write_text(json.dumps(output, indent=2, default=str), encoding="utf-8")
    return output


def main() -> None:
    """CLI entrypoint for LRSCP."""
    config = LrscpPipelineConfig.create_default(Path(__file__).resolve().parent)
    kpis = execute_lrscp_pipeline(config)["primary_kpis"]
    print(
        f"Completed LRSCP | median |error| incurred CL={kpis['incurred_cl_median_abs_error_pct']:.1f}% "
        f"paid CL={kpis['paid_cl_median_abs_error_pct']:.1f}% | 90% coverage Mack={kpis['mack_90_coverage_pct']:.1f}% "
        f"ODP={kpis['odp_90_coverage_pct']:.1f}%"
    )


if __name__ == "__main__":
    main()
