"""Zero-network unit tests for data_engine.py using JSON fixtures and monkeypatch."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import data_engine

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _load_fixture(name: str) -> pd.DataFrame:
    payload = json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))
    return pd.DataFrame(payload)


def test_detect_anomalies_empty_dataframe() -> None:
    empty = pd.DataFrame()
    result = data_engine.detect_anomalies(empty)
    assert result.empty
    assert list(result.columns) == data_engine.ANOMALY_COLS


def test_detect_anomalies_flags_vol_oi_iv_and_stale_quotes() -> None:
    df = _load_fixture("spy_chain_sample.json")
    result = data_engine.detect_anomalies(
        df,
        max_spread_pct=0.15,
        vol_oi_ratio_thresh=3.0,
        iv_zscore_thresh=0.5,
    )

    by_symbol = {row["contractSymbol"]: row for _, row in result.iterrows()}
    assert "SPY260116C00590000" in by_symbol
    assert "UNUSUAL_VOL_OI" in by_symbol["SPY260116C00590000"]["anomaly_flags"]
    assert "SPY260116C00620000" in by_symbol
    assert "WIDE_OR_STALE_QUOTE" in by_symbol["SPY260116C00620000"]["anomaly_flags"]


def test_nan_and_inf_records_are_json_safe() -> None:
    df = _load_fixture("illiquid_nan_chain.json")
    anomalies = data_engine.detect_anomalies(df)
    records = data_engine.records_to_json_safe(anomalies, limit=10)

    serialized = json.dumps(records, allow_nan=False)
    decoded = json.loads(serialized)
    assert isinstance(decoded, list)
    for row in decoded:
        for val in row.values():
            if isinstance(val, float):
                assert not math.isnan(val) and not math.isinf(val)


def test_get_options_chain_uses_fast_info_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls_df = pd.DataFrame(
        [
            {
                "contractSymbol": "TEST260116C00100000",
                "strike": 100.0,
                "volume": 200,
                "openInterest": 50,
            }
        ]
    )
    puts_df = pd.DataFrame(
        [
            {
                "contractSymbol": "TEST260116P00100000",
                "strike": 100.0,
                "volume": 100,
                "openInterest": 50,
            }
        ]
    )

    class DummyTicker:
        def __init__(self, symbol: str) -> None:
            self.symbol = symbol
            self.options = ("2026-01-16",)
            self.fast_info = {"lastPrice": 102.5}

        def option_chain(self, exp: str):
            return SimpleNamespace(calls=calls_df, puts=puts_df)

        def history(self, period: str = "1d"):
            return pd.DataFrame({"Close": np.array([], dtype=float)})

    monkeypatch.setattr(data_engine.yf, "Ticker", DummyTicker)

    df, exp, spot = data_engine.get_options_chain("TEST", expiration_idx=0)
    assert exp == "2026-01-16"
    assert spot == pytest.approx(102.5)
    assert set(df["type"]) == {"CALL", "PUT"}
