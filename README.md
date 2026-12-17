<div align="center">

# 🏭 Supply Chain Disruption Prediction System

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Model%20Benchmark-EB5424)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainability-7B2CBF)](https://shap.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live%20Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-4%20Models-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

*Automated semiconductor supply-chain disruption forecasting pipeline integrating **Producer Price Index (PPI)** signals, global news headlines, and **SEC filing** text extraction into validated tabular features, benchmarking 4 ML algorithms with **SHAP** explainability in a live **Streamlit** dashboard.*

</div>

> **Clean-Room Portfolio Note:** This repository is a self-contained open-source implementation built from scratch for public portfolio demonstration using synthetic & public-format semiconductor benchmarks (PPI, RSS news, SEC EDGAR filing snippets). It contains zero proprietary employer code, credentials, or confidential data.

---

## 🏗️ Pipeline Architecture

```mermaid
flowchart LR
    PPI["Producer Price Index<br/>(Semiconductor Manufacturing)"] --> Ingest["Automated Ingestion<br/>& Schema Validator"]
    News["Global News Feeds<br/>(Supply Bottleneck Signals)"] --> Ingest
    SEC["SEC 10-K / 8-K Risk Filings<br/>(Unstructured Text)"] --> Ingest
    Ingest --> Transform["Text-to-Tabular Feature<br/>Extraction Pipeline (Pandas)"]
    Transform --> Bench["4-Model Temporal Benchmark<br/>LR / RF / GradientBoosting / XGBoost"]
    Bench --> SHAP["SHAP TreeExplainer<br/>Feature Attributions"]
    SHAP --> UI["Live Streamlit Risk<br/>& Explainability Dashboard"]
```

---

## 📊 4-Model Benchmark & Feature Engineering

The transformation workflow validates and converts unstructured headlines + filing risk paragraphs into structured numerical features:
- `ppi_mom_pct` & `ppi_3m_vol`: Producer Price Index momentum and rolling volatility
- `bottleneck_term_density`: Frequency of wafer, lithography, lead-time, and fab-constraint cues
- `news_disruption_sentiment`: Normalized negative risk polarity across semiconductor news
- `sec_risk_disclosure_score`: Risk-factor intensity extracted from filing text
- `lead_time_pressure_index`: Composite rolling supply stress indicator

---

## 📂 Project Structure

```text
supply-chain-disruption-predictor/
├── app/
│   └── dashboard.py           # Live Streamlit dashboard (benchmark table + SHAP + simulator)
├── src/
│   ├── ingestion/collectors.py # PPI, global news & SEC EDGAR-style collectors + generator
│   ├── features/pipeline.py   # Unstructured text -> validated Pandas tabular features
│   └── ml/benchmark.py        # 4-algorithm benchmark + SHAP TreeExplainer attributions
├── tests/
│   └── test_pipeline.py       # End-to-end ingestion, validation, benchmark & SHAP tests
├── pyproject.toml
└── requirements.txt
```

---

## 🚀 Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pytest -v
streamlit run app/dashboard.py
```
