from __future__ import annotations

import pandas as pd
import streamlit as st

from src.features.pipeline import FEATURE_COLUMNS, transform_signals_to_tabular
from src.ingestion.collectors import RawSupplySignal, ingest_synthetic_semiconductor_signals
from src.ml.benchmark import benchmark_four_models

st.set_page_config(page_title="Supply Chain Disruption Predictor", page_icon="🏭", layout="wide")
st.title("🏭 Semiconductor Supply Chain Disruption Predictor")
st.caption("Clean-room open-source portfolio pipeline: PPI + Global News + SEC Filings → XGBoost + SHAP")

signals = ingest_synthetic_semiconductor_signals()
df = transform_signals_to_tabular(signals)
res = benchmark_four_models(df)

c1, c2 = st.columns(2)
with c1:
    st.subheader("4-Model Temporal Benchmark")
    st.dataframe(pd.DataFrame(res["leaderboard"]), use_container_width=True)
with c2:
    st.subheader("Global SHAP Feature Importance (XGBoost)")
    st.bar_chart(pd.DataFrame(res["shap_summary"]).set_index("feature"))

st.subheader("Predicted Disruption Risk Timeline (Test Window)")
timeline_df = pd.DataFrame(
    {"period": res["test_periods"], "disruption_prob": res["test_probs"]}
).set_index("period")
st.line_chart(timeline_df)

st.subheader("Interactive Scenario Scorer")
with st.form("sim"):
    ppi_val = st.number_input("Producer Price Index", value=128.5)
    headline = st.text_input(
        "News Headline",
        "Foundry wafer lithography bottleneck extends chip lead times",
    )
    sec_text = st.text_input(
        "SEC Filing Risk Excerpt",
        "Item 1A Risk Factors: Substrate supply constraints and export delays.",
    )
    if st.form_submit_button("Score Disruption Risk"):
        custom_df = transform_signals_to_tabular(
            [
                RawSupplySignal(
                    period="2026-12-17",
                    ppi_index=ppi_val,
                    news_headline=headline,
                    sec_filing_excerpt=sec_text,
                )
            ]
        )
        prob = float(res["xgb_model"].predict_proba(custom_df[FEATURE_COLUMNS])[0][1])
        st.metric("Predicted Disruption Probability", f"{prob:.1%}")
