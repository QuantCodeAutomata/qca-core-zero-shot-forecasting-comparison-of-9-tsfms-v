"""
results_writer.py — Write RESULTS.md summarising all experiment outputs.
"""

from pathlib import Path
from typing import Any

import pandas as pd

RESULTS_DIR = Path(__file__).parent / "results"


def _df_to_md(df: pd.DataFrame) -> str:
    """Return a GitHub-flavoured Markdown table for a DataFrame."""
    if df is None or df.empty:
        return "_No data available._"
    try:
        return df.round(4).to_markdown()
    except Exception:
        return df.round(4).to_string()


def _section(title: str, level: int = 2) -> str:
    return f"\n{'#' * level} {title}\n"


def _unavailable() -> str:
    return "\nNot available\n"


def _is_empty(obj: Any) -> bool:
    """Return True when obj is None, an empty dict, or an empty DataFrame."""
    if obj is None:
        return True
    if isinstance(obj, dict):
        return len(obj) == 0
    if isinstance(obj, pd.DataFrame):
        return obj.empty
    return False


# ── per-experiment renderers ──────────────────────────────────────────────────

def _render_exp1(result: dict) -> str:
    lines = [_section("Experiment 1 — Core Zero-Shot Forecasting Comparison")]
    lines.append(
        "QLIKE ratios relative to Log-HAR benchmark across all assets and horizons.\n"
        "Values < 1 indicate the model beats Log-HAR on QLIKE loss.\n"
    )

    agg = result.get("aggregate_table")
    summaries = result.get("summaries")

    lines.append(_section("Aggregate QLIKE Ratio Table", level=3))
    if _is_empty(agg):
        lines.append(_unavailable())
    else:
        lines.append(_df_to_md(agg))

    lines.append(_section("Per-Asset Summary", level=3))
    if _is_empty(summaries):
        lines.append(_unavailable())
    else:
        lines.append(f"Results available for {len(summaries)} (asset, horizon) pairs.\n")

    return "\n".join(lines)


def _render_exp2(result: dict) -> str:
    lines = [_section("Experiment 2 — Statistical Inference (DM / MCS / MZ / GR)")]
    lines.append(
        "Diebold-Mariano pairwise tests, Model Confidence Set inclusion rates, "
        "Mincer-Zarnowitz calibration checks, and Giacomini-Rossi fluctuation tests.\n"
    )

    if _is_empty(result):
        lines.append(_unavailable())
        return "\n".join(lines)

    for key, val in result.items():
        lines.append(_section(key.replace("_", " ").title(), level=3))
        if isinstance(val, pd.DataFrame):
            lines.append(_df_to_md(val) + "\n")
        elif isinstance(val, dict):
            lines.append(f"Keys: {list(val.keys())}\n")
        else:
            lines.append(f"{val}\n")

    return "\n".join(lines)


def _render_exp3(result: dict) -> str:
    lines = [_section("Experiment 3 — MZ Recalibration Robustness")]
    lines.append(
        "Comparison of raw vs. Mincer-Zarnowitz recalibrated forecasts. "
        "Shows whether bias correction improves QLIKE across models.\n"
    )

    comparison_table = result.get("comparison_table")

    lines.append(_section("Raw vs. Post-MZ QLIKE Ratio Table", level=3))
    if _is_empty(comparison_table):
        lines.append(_unavailable())
    else:
        lines.append(_df_to_md(comparison_table))

    return "\n".join(lines)


def _render_exp4(result: dict) -> str:
    lines = [_section("Experiment 4 — Robustness Checks")]
    lines.append(
        "Sub-sample stability (pre/post-COVID), context-length sensitivity, "
        "alternative target normalisation, and median-aggregation robustness.\n"
    )

    if _is_empty(result):
        lines.append(_unavailable())
        return "\n".join(lines)

    for key, val in result.items():
        lines.append(_section(key.replace("_", " ").title(), level=3))
        if isinstance(val, pd.DataFrame):
            lines.append(_df_to_md(val) + "\n")
        elif isinstance(val, dict):
            lines.append(f"Sub-keys: {list(val.keys())}\n")
        else:
            lines.append(f"{val}\n")

    return "\n".join(lines)


def _render_exp5(result: dict) -> str:
    lines = [_section("Experiment 5 — Forecast Combination (TTM + Log-HAR)")]
    lines.append(
        "Combination forecasts constructed from TTM stub and Log-HAR outputs. "
        "Equal weights, inverse-QLIKE, and OLS pooling schemes are evaluated.\n"
    )

    agg = result.get("aggregate_table")

    lines.append(_section("Combination Aggregate QLIKE Ratio Table", level=3))
    if _is_empty(agg):
        lines.append(_unavailable())
    else:
        lines.append(_df_to_md(agg))

    return "\n".join(lines)


def _render_exp6(result: dict) -> str:
    lines = [_section("Experiment 6 — Architecture Heterogeneity Analysis")]
    lines.append(
        "Examines cross-asset dispersion of QLIKE gains per TSFM architecture "
        "and links performance to realised-volatility persistence (ACF-lag-1).\n"
    )

    if _is_empty(result):
        lines.append(_unavailable())
        return "\n".join(lines)

    for key, val in result.items():
        lines.append(_section(key.replace("_", " ").title(), level=3))
        if isinstance(val, pd.DataFrame):
            lines.append(_df_to_md(val) + "\n")
        elif isinstance(val, dict):
            lines.append(f"Sub-keys: {list(val.keys())}\n")
        else:
            lines.append(f"{val}\n")

    return "\n".join(lines)


# ── public API ────────────────────────────────────────────────────────────────

def write_results_md(all_results: dict, assets: list, horizons: list) -> None:
    """
    Write results/RESULTS.md summarising outputs from all 6 experiments.

    Parameters
    ----------
    all_results : dict
        Keys may include 'exp1' … 'exp6'; all are optional.
    assets : list
        Asset tickers used in the run.
    horizons : list
        Forecast horizons (days) used in the run.
    """
    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / "RESULTS.md"

    renderers = {
        "exp1": _render_exp1,
        "exp2": _render_exp2,
        "exp3": _render_exp3,
        "exp4": _render_exp4,
        "exp5": _render_exp5,
        "exp6": _render_exp6,
    }

    lines = [
        "# Experiment Results\n",
        "_Auto-generated by `results_writer.write_results_md`._\n",
        f"**Assets ({len(assets)}):** {', '.join(assets[:10])}"
        + (" …" if len(assets) > 10 else "") + "\n",
        f"**Horizons:** {horizons}\n",
        "---\n",
    ]

    for key, renderer in renderers.items():
        result = all_results.get(key)
        if _is_empty(result):
            lines.append(_section(f"Experiment {key[-1]} — (results not available)"))
            lines.append("\nNot available\n")
        else:
            try:
                lines.append(renderer(result))
            except Exception as exc:
                lines.append(_section(f"Experiment {key[-1]} — render error"))
                lines.append(f"\nError rendering results: {exc}\n")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  Wrote {out_path}")
