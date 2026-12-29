"""
What this does: Fetches options-chain data and flags unusual quotes, volume spikes,
and implied-volatility outliers.
Why it exists: Raw option chains contain missing values, wide spreads, and noisy
rows that need deterministic math and clean JSON records before the AI ever sees them.
Analogy: A market-data inspector that sorts, scores, and stamps every row before
handing a receipt-ready stack to the analyst.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

ANOMALY_COLS = [
    "contractSymbol",
    "type",
    "strike",
    "bid",
    "ask",
    "mid",
    "spread_pct",
    "volume",
    "openInterest",
    "vol_oi_ratio",
    "impliedVolatility",
    "iv_zscore",
    "anomaly_flags",
]


def get_options_chain(
    ticker: str = "SPY", expiration_idx: int = 0
) -> tuple[pd.DataFrame, str, float]:
    """Pulls calls and puts for a given ticker and expiration index."""
    t = yf.Ticker(ticker)
    expirations = t.options
    if not expirations:
        raise ValueError(f"No options data found for ticker: {ticker}")

    idx = max(0, min(expiration_idx, len(expirations) - 1))
    exp = expirations[idx]
    chain = t.option_chain(exp)

    calls = chain.calls.copy()
    calls["type"] = "CALL"
    puts = chain.puts.copy()
    puts["type"] = "PUT"

    df = pd.concat([calls, puts], ignore_index=True)

    # Get latest underlying price with a fast_info fallback
    hist = t.history(period="1d")
    spot_price = float(hist["Close"].iloc[-1]) if not hist.empty else 0.0
    if spot_price <= 0.0:
        try:
            fast_price = t.fast_info.get("lastPrice") or t.fast_info.get(
                "regularMarketPrice"
            )
            if fast_price:
                spot_price = float(fast_price)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            logger.debug("fast_info spot fallback failed for %s: %s", ticker, exc)

    return df, exp, spot_price


def detect_anomalies(
    df: pd.DataFrame,
    max_spread_pct: float = 0.15,
    vol_oi_ratio_thresh: float = 3.0,
    iv_zscore_thresh: float = 2.0,
) -> pd.DataFrame:
    """Flags stale/wide quotes, unusual volume/OI, and IV spikes."""
    if df.empty:
        return pd.DataFrame(columns=ANOMALY_COLS)

    work = df.copy()

    # Coerce numeric columns safely and fill NaNs
    for col in ["bid", "ask", "volume", "openInterest", "impliedVolatility"]:
        work[col] = pd.to_numeric(work.get(col, 0.0), errors="coerce").fillna(0.0)

    # Mid price and bid-ask spread %
    work["mid"] = (work["bid"] + work["ask"]) / 2.0
    work["spread_pct"] = np.where(
        work["mid"] > 0, (work["ask"] - work["bid"]) / work["mid"], np.nan
    )

    # Volume / Open Interest ratio
    work["vol_oi_ratio"] = np.where(
        work["openInterest"] > 0, work["volume"] / work["openInterest"], np.nan
    )

    # Anomaly 1: Wide / Stale Quote (or zero-bid with non-zero ask)
    flag_wide = (work["spread_pct"] > max_spread_pct) | (
        (work["bid"] == 0) & (work["ask"] > 0.05)
    )

    # Anomaly 2: Unusual Volume vs Open Interest (min volume 50 to avoid noise)
    flag_vol = (work["vol_oi_ratio"] > vol_oi_ratio_thresh) & (work["volume"] >= 50)

    # Anomaly 3: IV Outlier within the same option type (Z-score)
    work["iv_zscore"] = 0.0
    for opt_type in ["CALL", "PUT"]:
        mask = work["type"] == opt_type
        iv_series = work.loc[mask, "impliedVolatility"]
        std = iv_series.std()
        if pd.notna(std) and std > 0:
            work.loc[mask, "iv_zscore"] = (iv_series - iv_series.mean()) / std

    flag_iv = work["iv_zscore"].abs() > iv_zscore_thresh

    def build_reasons(row: pd.Series) -> str:
        reasons = []
        if (row["spread_pct"] > max_spread_pct) or (
            row["bid"] == 0 and row["ask"] > 0.05
        ):
            reasons.append("WIDE_OR_STALE_QUOTE")
        if row["vol_oi_ratio"] > vol_oi_ratio_thresh and row["volume"] >= 50:
            reasons.append("UNUSUAL_VOL_OI")
        if abs(row["iv_zscore"]) > iv_zscore_thresh:
            reasons.append("IV_OUTLIER")
        return ", ".join(reasons)

    anomalies = work[flag_wide | flag_vol | flag_iv].copy()
    if anomalies.empty:
        return pd.DataFrame(columns=ANOMALY_COLS)

    anomalies["anomaly_flags"] = anomalies.apply(build_reasons, axis=1)
    out = anomalies[ANOMALY_COLS].replace([np.inf, -np.inf], np.nan)
    return out.sort_values(by=["type", "strike"]).reset_index(drop=True)


def records_to_json_safe(df: pd.DataFrame, limit: int = 10) -> list[dict]:
    """Converts a DataFrame slice into strict JSON-safe records (no NaN/Inf)."""
    if df.empty or limit <= 0:
        return []
    sliced = df.head(limit).copy().replace([np.inf, -np.inf], np.nan)
    cleaned = sliced.astype(object).where(pd.notna(sliced), None)
    return cleaned.to_dict(orient="records")
