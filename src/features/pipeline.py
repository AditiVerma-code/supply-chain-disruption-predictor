from __future__ import annotations

import re
from typing import Sequence

import pandas as pd

from src.ingestion.collectors import RawSupplySignal

BOTTLENECK_TERMS = {
    "shortage",
    "bottleneck",
    "delay",
    "delays",
    "constraints",
    "congestion",
    "extended",
    "tighten",
    "lithography",
    "substrate",
    "export",
    "risk",
}
STABILITY_TERMS = {
    "normalizes",
    "stabilize",
    "balanced",
    "steady",
    "improved",
    "adequate",
    "reduced",
}

FEATURE_COLUMNS = [
    "ppi_index",
    "ppi_mom_pct",
    "ppi_3w_vol",
    "bottleneck_term_density",
    "news_disruption_sentiment",
    "sec_risk_disclosure_score",
]


def _score_text_cues(text: str) -> tuple[float, float]:
    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    if not tokens:
        return 0.0, 0.0
    neg = sum(1 for t in tokens if t in BOTTLENECK_TERMS)
    pos = sum(1 for t in tokens if t in STABILITY_TERMS)
    density = neg / len(tokens)
    sentiment = (neg - pos) / max(1, neg + pos)
    return round(density, 4), round(sentiment, 4)


def transform_signals_to_tabular(signals: Sequence[RawSupplySignal]) -> pd.DataFrame:
    """Convert raw multi-source text + PPI signals into validated tabular features."""
    rows: list[dict] = []
    for sig in signals:
        n_density, n_sent = _score_text_cues(sig.news_headline)
        s_density, s_sent = _score_text_cues(sig.sec_filing_excerpt)
        rows.append(
            {
                "period": sig.period,
                "ppi_index": sig.ppi_index,
                "bottleneck_term_density": round((n_density + s_density) / 2.0, 4),
                "news_disruption_sentiment": n_sent,
                "sec_risk_disclosure_score": round(max(0.0, s_sent) * (1.0 + s_density * 5.0), 4),
                "disruption_label": sig.disruption_label,
            }
        )

    df = pd.DataFrame(rows).sort_values("period").reset_index(drop=True)
    df["ppi_mom_pct"] = df["ppi_index"].pct_change().fillna(0.0).round(4)
    df["ppi_3w_vol"] = df["ppi_index"].rolling(window=3, min_periods=1).std().fillna(0.0).round(4)

    # Schema validation before downstream ML
    for col in FEATURE_COLUMNS:
        if df[col].isna().any():
            raise ValueError(f"Validated feature table contains NaNs in column '{col}'.")
    return df
