import yfinance as yf
import pandas as pd
import numpy as np


def get_options_chain(ticker: str = "SPY", expiration_idx: int = 0) -> tuple[pd.DataFrame, str, float]:
    """Pulls calls and puts for a given ticker and expiration index."""
    t = yf.Ticker(ticker)
    expirations = t.options
    if not expirations:
        raise ValueError(f"No options data found for ticker: {ticker}")

    exp = expirations[min(expiration_idx, len(expirations) - 1)]
    chain = t.option_chain(exp)

    calls = chain.calls.copy()
    calls["type"] = "CALL"
    puts = chain.puts.copy()
    puts["type"] = "PUT"

    df = pd.concat([calls, puts], ignore_index=True)

    # Get latest underlying price
    hist = t.history(period="1d")
    spot_price = float(hist["Close"].iloc[-1]) if not hist.empty else 0.0

    return df, exp, spot_price


def detect_anomalies(
    df: pd.DataFrame,
    max_spread_pct: float = 0.15,
    vol_oi_ratio_thresh: float = 3.0,
    iv_zscore_thresh: float = 2.0,
) -> pd.DataFrame:
    """Flags stale/wide quotes, unusual volume/OI, and IV spikes."""
    work = df.copy()

    # Fill NaNs safely
    work["bid"] = work["bid"].fillna(0.0)
    work["ask"] = work["ask"].fillna(0.0)
    work["volume"] = work["volume"].fillna(0.0)
    work["openInterest"] = work["openInterest"].fillna(0.0)
    work["impliedVolatility"] = work["impliedVolatility"].fillna(0.0)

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
        if std and std > 0:
            work.loc[mask, "iv_zscore"] = (iv_series - iv_series.mean()) / std

    flag_iv = work["iv_zscore"].abs() > iv_zscore_thresh

    # Build human-readable reason tags
    def build_reasons(row):
        reasons = []
        if (row["spread_pct"] > max_spread_pct) or (row["bid"] == 0 and row["ask"] > 0.05):
            reasons.append("WIDE_OR_STALE_QUOTE")
        if row["vol_oi_ratio"] > vol_oi_ratio_thresh and row["volume"] >= 50:
            reasons.append("UNUSUAL_VOL_OI")
        if abs(row["iv_zscore"]) > iv_zscore_thresh:
            reasons.append("IV_OUTLIER")
        return ", ".join(reasons)

    anomalies = work[flag_wide | flag_vol | flag_iv].copy()
    anomalies["anomaly_flags"] = anomalies.apply(build_reasons, axis=1)

    cols = [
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
    return anomalies[cols].sort_values(by=["type", "strike"]).reset_index(drop=True)