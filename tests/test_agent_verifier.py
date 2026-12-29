"""Zero-network tests for agent.py structured verification, retries, and fallback."""

from __future__ import annotations

from agent import AnomalySummary, DecisionReceipt, run_copilot


def _sample_rows() -> list[dict]:
    return [
        {
            "contractSymbol": "SPY260116C00590000",
            "type": "CALL",
            "strike": 590.0,
            "volume": 6500,
            "openInterest": 1200,
            "anomaly_flags": "UNUSUAL_VOL_OI",
        }
    ]


def test_empty_rows_skips_llm_and_returns_needs_review() -> None:
    called = False

    def _runner(prompt: str, system_prompt: str):
        nonlocal called
        called = True
        return {}

    summary, receipt = run_copilot("SPY", [], llm_runner=_runner)
    assert not called
    assert isinstance(summary, AnomalySummary)
    assert isinstance(receipt, DecisionReceipt)
    assert receipt.status == "needs_review"
    assert receipt.attempts_used == 0


def test_retries_on_mismatch_then_passes_verification() -> None:
    responses = [
        {
            "contract_symbol": "SPY260116C00590000",
            "direction_bias": "bullish",
            "cited_volume": 999999,
            "cited_open_interest": 1200,
            "confidence": "high",
            "headline": "SPY call spike",
            "plain_summary": "Heavy call buying appeared relative to open interest.",
            "risk_note": "Unusual volume can reflect hedging or closing trades.",
        },
        {
            "contract_symbol": "SPY260116C00590000",
            "direction_bias": "bullish",
            "cited_volume": 6500,
            "cited_open_interest": 1200,
            "confidence": "medium",
            "headline": "SPY 590C volume spike",
            "plain_summary": "Volume of 6,500 exceeded open interest of 1,200 on the 590 call.",
            "risk_note": "Verify liquidity and spread before drawing conclusions.",
        },
    ]
    idx = 0

    def _runner(prompt: str, system_prompt: str):
        nonlocal idx
        payload = responses[min(idx, len(responses) - 1)]
        idx += 1
        return payload

    summary, receipt = run_copilot(
        "SPY", _sample_rows(), max_retries=2, llm_runner=_runner
    )
    assert receipt.status == "verified"
    assert receipt.attempts_used == 2
    assert summary.cited_volume == 6500


def test_exhausted_retries_route_to_safe_fallback() -> None:
    def _bad_runner(prompt: str, system_prompt: str):
        return {
            "contract_symbol": "FAKE_CONTRACT_999",
            "direction_bias": "bullish",
            "cited_volume": 123,
            "cited_open_interest": 456,
            "confidence": "high",
            "headline": "Hallucinated contract",
            "plain_summary": "This contract is not in the fetched chain.",
            "risk_note": "High hallucination risk.",
        }

    summary, receipt = run_copilot(
        "SPY", _sample_rows(), max_retries=2, llm_runner=_bad_runner
    )
    assert receipt.status == "needs_review"
    assert receipt.attempts_used == 3
    assert summary.contract_symbol == "UNVERIFIED"
