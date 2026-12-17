from __future__ import annotations

from typing import Optional

import httpx
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field


class RawSupplySignal(BaseModel):
    period: str
    ppi_index: float = Field(gt=0)
    news_headline: str = Field(min_length=3)
    sec_filing_excerpt: str = Field(min_length=3)
    disruption_label: Optional[int] = Field(default=None, ge=0, le=1)


def fetch_sec_edgar_submissions(cik_padded: str = "0001045810") -> dict:
    """Fetch public SEC EDGAR company submissions JSON (compliant User-Agent required)."""
    url = f"https://data.sec.gov/submissions/CIK{cik_padded}.json"
    with httpx.Client(
        timeout=10.0,
        headers={"User-Agent": "SupplyChainResearchPortfolio contact@example.com"},
    ) as client:
        resp = client.get(url)
        resp.raise_for_status()
        return resp.json()


def ingest_synthetic_semiconductor_signals(n_periods: int = 180, seed: int = 42) -> list[RawSupplySignal]:
    """Generate a reproducible multi-source semiconductor dataset (PPI, News, SEC filings)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n_periods, freq="W")
    signals: list[RawSupplySignal] = []

    disruption_news = [
        "Wafer lithography bottleneck and neon gas shortage extend automotive chip lead times",
        "Foundry capacity utilization hits 99% amid substrate shortage and export delays",
        "Port congestion and packaging constraints tighten microcontroller inventory levels",
    ]
    calm_news = [
        "Semiconductor fab expansion stays on schedule as wafer inventory normalizes",
        "Memory and logic lead times stabilize with balanced foundry utilization",
        "Chipmakers report steady raw silicon shipments and improved logistics throughput",
    ]
    disruption_sec = [
        "Item 1A Risk Factors: Extended lead times for foundry wafers and substrate supply constraints may delay revenue.",
        "Item 1A Risk Factors: Geopolitical export restrictions and packaging bottlenecks create material supply risk.",
    ]
    calm_sec = [
        "Item 7 MD&A: Multi-sourcing agreements and buffer inventory reduced component lead-time variance.",
        "Item 7 MD&A: Supplier capacity commitments remain adequate for projected wafer demand.",
    ]

    ppi = 112.0
    for i, dt in enumerate(dates):
        regime_stress = 1 if (i % 24 in range(5, 13) or rng.random() < 0.28) else 0
        delta = rng.uniform(0.6, 2.8) if regime_stress else rng.uniform(-0.8, 0.7)
        ppi = max(95.0, round(ppi + delta, 2))
        news = (
            disruption_news[i % len(disruption_news)]
            if regime_stress
            else calm_news[i % len(calm_news)]
        )
        sec = (
            disruption_sec[i % len(disruption_sec)]
            if regime_stress
            else calm_sec[i % len(calm_sec)]
        )
        # Add realistic noise to label so F1 benchmark reflects genuine generalization challenge
        noisy_flip = rng.random() < 0.1
        label = int(1 - regime_stress) if noisy_flip else regime_stress
        signals.append(
            RawSupplySignal(
                period=dt.strftime("%Y-%m-%d"),
                ppi_index=ppi,
                news_headline=news,
                sec_filing_excerpt=sec,
                disruption_label=label,
            )
        )
    return signals
