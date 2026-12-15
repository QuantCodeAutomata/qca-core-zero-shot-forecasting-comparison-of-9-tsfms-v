# TSFMs vs Econometric Models: Realized Volatility Forecasting

A reproducible comparison of **9 zero-shot Time Series Foundation Models (TSFMs)** against **8 econometric benchmarks** for realized-volatility forecasting across **50 assets** at daily frequency.

---

## Overview

This repository reproduces the experimental framework from the VOLARE-style benchmark, evaluating whether large pre-trained TSFMs can challenge purpose-built econometric models on the task of realized-volatility (RV) prediction. All models are compared under a strict rolling-window, zero-shot evaluation protocol using QLIKE loss (Patton 2011) as the primary metric and MSE as a secondary metric.

---

## Data

Synthetic realized measures are generated following the VOLARE dataset structure, providing five daily time-series per asset:

| Measure | Description |
|---------|-------------|
| **RV** | Realized Variance |
| **BPV** | Bipower Variation (jump-robust) |
| **RSpos** | Positive Semi-variance |
| **RSneg** | Negative Semi-variance |
| **RQ** | Realized Quarticity (for HARQ scaling) |

Data covers 50 assets across three classes:
- **Equities** — 30 individual stocks (S&P 500 constituents)
- **FX Pairs** — 10 currency pairs
- **Futures** — 10 commodity and index futures

Replace `data/synthetic.py` with a real data loader (e.g. Oxford-Man Institute, VOLARE) to run on live data.

---

## Models

### Econometric Benchmarks (8)

| Model | Description |
|-------|-------------|
| **HAR** | Heterogeneous Autoregressive model (Corsi 2009) |
| **HAR-J** | HAR with jump component |
| **HAR-RS** | HAR with signed semi-variances |
| **HARQ** | HAR with realized quarticity scaling |
| **Log-HAR** | Log-scale HAR *(primary benchmark)* |
| **ARFIMA** | Autoregressive Fractionally Integrated Moving Average |
| **ARMA** | ARMA(1,1) on log-RV |
| **MEM** | Multiplicative Error Model |

### TSFM Stubs (9)

| Model | Context Limit |
|-------|--------------|
| **Chronos-Bolt-S** | 1 000 |
| **Chronos-Bolt-B** | 1 000 |
| **Moirai-2.0-S** | 1 000 |
| **Moirai-MoE-S** | 512 |
| **Lag-Llama** | 1 000 |
| **TimesFM-2.5** | 1 000 |
| **Toto** | 1 000 |
| **Sundial** | 1 000 |
| **TTM** | 512 |

> **Note:** TSFM stubs in `src/models/tsfm_stubs.py` use AR(1)-based placeholders. Replace with real model inference when GPU resources and model weights are available.

---

## Experiments

| # | Name | Description |
|---|------|-------------|
| **1** | Core Comparison | Rolling zero-shot QLIKE and MSE evaluation of all 17 models across 50 assets and horizons h ∈ {1, 5, 22} |
| **2** | Statistical Inference | Diebold-Mariano pairwise tests, Model Confidence Set (Hansen et al. 2011), Mincer-Zarnowitz calibration, and Giacomini-Rossi (2010) fluctuation test |
| **3** | MZ Recalibration | Expanding-window Mincer-Zarnowitz recalibration of raw TSFM forecasts and robustness analysis |
| **4** | Robustness Checks | Sub-sample stability (pre/post-COVID), context-length sensitivity, alternative target normalisation, and median aggregation |
| **5** | Forecast Combination | Equal-weight, inverse-QLIKE, and OLS combination of TTM + Log-HAR; tests whether hybrid forecasts dominate individual models |
| **6** | Heterogeneity Analysis | Cross-asset dispersion of QLIKE gains per TSFM architecture and correlation with RV persistence (ACF lag-1) |

---

## Quick Start

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run all experiments

```bash
# Quick smoke-test (5 assets, h=1 only, window=300)
python run_all_experiments.py --quick

# Moderate run (10 equities + 2 FX + 2 futures, all horizons)
python run_all_experiments.py

# Full reproduction (50 assets, all horizons — slow)
python run_all_experiments.py --full
```

### Run tests

```bash
pytest tests/ -v
```

---

## Results

All outputs are written to the `results/` directory:

| File | Contents |
|------|----------|
| `results/RESULTS.md` | Auto-generated Markdown summary of all experiments |
| `results/exp1_aggregate_qlike_ratios.csv` | Cross-asset aggregate QLIKE ratio table |
| `results/exp1_forecasts.parquet` | Full rolling forecast panel (shared across experiments) |
| `results/exp3_recalib_aggregate_table.csv` | MZ recalibration comparison table |
| `results/exp5_combination_aggregate.csv` | Forecast combination QLIKE ratios |
| `results/*.png` | Diagnostic plots |

---

## Repository Structure

```
src/
  evaluation/       # Metrics, DM, MCS, MZ, GR tests, rolling pipeline
  models/           # HAR family models and TSFM stubs
  utils/
data/               # Synthetic data generator and asset lists
exp/                # Experiment scripts (exp_1 … exp_6)
tests/              # Pytest test suite
results/            # Output artifacts (git-ignored except RESULTS.md)
run_all_experiments.py
results_writer.py
```

---

## Citation

If you use this codebase, please cite the original VOLARE benchmark and relevant model papers (Corsi 2009; Hansen, Lunde & Nason 2011; Patton 2011; Giacomini & Rossi 2010).

---

Generated by [QuantCode Automata](https://qca.limex.pro).
