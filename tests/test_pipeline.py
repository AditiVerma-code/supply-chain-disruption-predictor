from __future__ import annotations

from src.features.pipeline import FEATURE_COLUMNS, transform_signals_to_tabular
from src.ingestion.collectors import ingest_synthetic_semiconductor_signals
from src.ml.benchmark import benchmark_four_models


def test_ingestion_feature_transform_and_four_model_shap_benchmark() -> None:
    signals = ingest_synthetic_semiconductor_signals(n_periods=160, seed=7)
    df = transform_signals_to_tabular(signals)
    assert len(df) == 160
    assert all(col in df.columns for col in FEATURE_COLUMNS)

    results = benchmark_four_models(df)
    assert len(results["leaderboard"]) == 4
    models_tested = {r["model"] for r in results["leaderboard"]}
    assert models_tested == {"LogisticRegression", "RandomForest", "GradientBoosting", "XGBoost"}
    assert results["leaderboard"][0]["f1"] > 0.6
    assert results["shap_matrix"].shape[1] == len(FEATURE_COLUMNS)
